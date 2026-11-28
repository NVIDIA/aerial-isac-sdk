#
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
#

"""5G NR Sionna simulation models.

Provides the CIR/PUSCH/SRS model stack used in bistatic ISAC simulation
notebooks:

- :class:`CIRGenerator`: stateful iterator over a ray-traced CIR tensor.
- :class:`UnshuffledCIRDataset`: ordered Sionna :class:`CIRDataset` wrapper.
- :class:`PUSCHModel`: full 5G NR PUSCH stack with LMMSE/K-Best detectors
  and channel estimation via SRS LS or DMRS.
- :class:`SRSModel`: subclass adding SRS pilot injection and LS despread,
  the main entry point for bistatic sensing.

Heavy dependency: sionna, torch. Import lazily to avoid loading at package
import time.
"""
from __future__ import annotations

import numpy as np
import torch
from sionna.phy.channel import ChannelModel, CIRDataset, OFDMChannel
from sionna.phy.channel.utils import cir_to_ofdm_channel, subcarrier_frequencies
from sionna.phy.mimo import KBestDetector, LinearDetector, StreamManagement
from sionna.phy.nr import PUSCHConfig, PUSCHReceiver, PUSCHTransmitter
from sionna.phy.utils import ebnodb2no

from aerial_isac.sensing.srs_pilot import build_srs_sequence

# =============================================================================
# CIR GENERATOR CLASS
# =============================================================================

class CIRGenerator:
    """Creates a stateful generator from ray-traced channel impulse responses.

    This generator wraps the CIR data (path coefficients `a` and delays `tau`)
    from Sionna RT's PathSolver for use with CIRDataset and OFDMChannel.

    For the bistatic radar setup:
    - 1 TX (transmitting RU acting as UE)
    - N RX (listening RUs acting as independent base stations)

    STATEFUL BEHAVIOR:
    - The generator tracks the current slot index internally
    - Each call yields a symbols_per_slot-symbol slice from the full CIR data
    - Consecutive calls yield consecutive time slices for continuous Doppler evolution
    - Call reset() to restart from slot 0

    Parameters
    ----------
    a : np.ndarray or torch.Tensor
        Path coefficients from ray tracing
        Shape: [num_rx, num_rx_ant, num_tx, num_tx_ant, num_paths, num_time_steps]
    tau : np.ndarray or torch.Tensor
        Path delays [s] from ray tracing
        Shape: [num_rx, num_tx, num_paths]
    symbols_per_slot : int, optional
        Number of OFDM symbols per slot (default: 14 for NR normal CP)

    Output (per call)
    -------
    a : torch.Tensor
        Path coefficients for the current slot
        Shape: [num_rx, num_rx_ant, num_tx, num_tx_ant, num_paths, symbols_per_slot]
    tau : torch.Tensor
        Path delays [s]
    """

    def __init__(self, a, tau, symbols_per_slot=14):
        # Store as numpy arrays (not GPU tensors) so the dataset generator reads
        # from CPU memory. This keeps the torch DataLoader pipeline off the GPU
        # hot path and avoids device round-trips between sub-batches of channel
        # estimation.
        if isinstance(a, torch.Tensor):
            a = a.detach().cpu().numpy()
        elif hasattr(a, 'numpy'):
            a = a.numpy()
        if isinstance(tau, torch.Tensor):
            tau = tau.detach().cpu().numpy()
        elif hasattr(tau, 'numpy'):
            tau = tau.numpy()

        self._a_full = np.array(a, dtype=np.complex64)
        self._tau = np.array(tau, dtype=np.float32)

        # Stateful slot tracking
        self._symbols_per_slot = symbols_per_slot
        self._current_slot = 0
        self._total_time_steps = a.shape[5]
        self._num_slots = self._total_time_steps // symbols_per_slot
        if self._num_slots < 1:
            raise ValueError(
                "CIRGenerator requires at least one full slot: "
                f"time_steps={self._total_time_steps}, symbols_per_slot={symbols_per_slot}"
            )

        # Store dimensions for reference
        self._num_rx = a.shape[0]
        self._num_rx_ant = a.shape[1]
        self._num_tx = a.shape[2]
        self._num_tx_ant = a.shape[3]
        self._num_paths = a.shape[4]
        self._num_time_steps = symbols_per_slot  # Per-slot time steps (for CIRDataset)

    def reset(self):
        """Reset the generator to start from slot 0."""
        self._current_slot = 0

    def __call__(self):
        """Generator that yields consecutive slot CIR samples."""
        while True:
            start_idx = self._current_slot * self._symbols_per_slot
            end_idx = start_idx + self._symbols_per_slot

            # Slice from CPU numpy array, safe for PyTorch dataset pipeline conversion
            # under any GPU memory state (avoids CUDA_ERROR_ILLEGAL_ADDRESS).
            a_slot = self._a_full[:, :, :, :, :, start_idx:end_idx]

            self._current_slot = (self._current_slot + 1) % self._num_slots

            yield a_slot, self._tau

    @property
    def num_rx(self):
        return self._num_rx

    @property
    def num_tx(self):
        return self._num_tx

    @property
    def num_paths(self):
        return self._num_paths

    @property
    def current_slot(self):
        return self._current_slot

    @property
    def num_slots(self):
        return self._num_slots


# =============================================================================
# UNSHUFFLED CIR DATASET (preserves temporal slot order for Doppler)
# =============================================================================

def _cir_collate_fn(batch):
    """Stack a list of (a, tau) CIR samples into a batch of torch tensors."""
    a_list, tau_list = zip(*batch, strict=True)
    a = torch.stack([torch.as_tensor(a) for a in a_list], dim=0)
    tau = torch.stack([torch.as_tensor(t) for t in tau_list], dim=0)
    return a, tau


class _UnshuffledCIRIterableDataset(torch.utils.data.IterableDataset):
    """Infinite iterable that preserves the generator's (temporal) ordering.

    Unlike Sionna's built-in dataset, this applies no shuffle buffer, so
    consecutive slots stay in order for coherent Doppler evolution.
    """

    def __init__(self, cir_generator):
        super().__init__()
        self._cir_generator = cir_generator

    def __iter__(self):
        return iter(self._cir_generator())


class UnshuffledCIRDataset(CIRDataset):
    """CIRDataset without the shuffle -- preserves temporal slot ordering for Doppler."""

    def __init__(self, cir_generator, batch_size, num_rx, num_rx_ant, num_tx,
                 num_tx_ant, num_paths, num_time_steps, precision=None, device=None,
                 **kwargs):
        # Call grandparent (ChannelModel) init, skipping CIRDataset.__init__ entirely
        ChannelModel.__init__(self, precision=precision, device=device, **kwargs)

        self._cir_generator = cir_generator
        self._batch_size = batch_size
        self._num_time_steps = num_time_steps
        self._num_rx = num_rx
        self._num_rx_ant = num_rx_ant
        self._num_tx = num_tx
        self._num_tx_ant = num_tx_ant
        self._num_paths = num_paths

        # NO shuffle -- preserve consecutive slot ordering.
        self._dataset = _UnshuffledCIRIterableDataset(cir_generator)
        self._create_dataloader()

    def _create_dataloader(self):
        """Create a DataLoader that batches consecutive (ordered) CIR samples."""
        self._dataloader = torch.utils.data.DataLoader(
            self._dataset,
            batch_size=self._batch_size,
            collate_fn=_cir_collate_fn,
        )
        self._iter = iter(self._dataloader)

    def reset_iterator(self):
        """Recreate the iterator so next batch starts from the generator's current state."""
        self._create_dataloader()


# =============================================================================
# PUSCH MODEL CLASS
# =============================================================================

class PUSCHModel:
    """Simulate PUSCH transmissions from transmitting RU to listening RUs.

    This model runs BER simulations for the bistatic radar scenario where
    one RU transmits PUSCH and the other RUs receive independently.

    The model is based on the Sionna Link-Level Simulations with RT notebook,
    adapted for the bistatic RU-to-RU scenario.

    Parameters
    ----------
    channel_model : sionna.phy.channel.CIRDataset
        Channel model based on ray-traced CIR
    perfect_csi : bool
        Determines if perfect CSI is assumed or if the CSI is estimated
    detector : str, one of ["lmmse", "kbest"]
        MIMO detector to be used
    num_prb : int
        Number of Physical Resource Blocks
    mcs_index : int, optional
        MCS index (default: 14)
    mcs_table : int, optional
        MCS table (default: 1)
    num_layers : int, optional
        Number of transmission layers (default: 1)
    num_tx_ant : int, optional
        Number of TX antennas (default: 1)
    subcarrier_spacing : float, optional
        Subcarrier spacing in Hz (default: 30e3)

    Input
    -----
    batch_size : int
        Number of simultaneously simulated slots
    ebno_db : float
        Signal-to-noise-ratio

    Output
    ------
    b : torch.Tensor
        Transmitted information bits
    b_hat : torch.Tensor
        Decoded information bits
    """

    def __init__(self,
                 channel_model,
                 perfect_csi,
                 detector,
                 num_prb,
                 mcs_index=14,
                 mcs_table=1,
                 num_layers=1,
                 num_tx_ant=1,
                 subcarrier_spacing=30e3):

        self._channel_model = channel_model
        self._perfect_csi = perfect_csi
        self._num_prb = num_prb
        self._mcs_index = mcs_index
        self._num_layers = num_layers
        self._mcs_table = mcs_table
        self._domain = "freq"
        self._num_tx_ant = num_tx_ant
        self._num_tx = 1  # Single transmitting RU
        self._subcarrier_spacing = subcarrier_spacing

        # PUSCHConfig for the transmitter (single UE)
        pusch_config = PUSCHConfig()
        pusch_config.carrier.subcarrier_spacing = self._subcarrier_spacing / 1000  # kHz
        pusch_config.carrier.n_size_grid = self._num_prb
        pusch_config.num_antenna_ports = self._num_tx_ant
        pusch_config.num_layers = self._num_layers

        # Use non-codebook precoding for single antenna (codebook requires >= 2 antennas)
        if self._num_tx_ant >= 2:
            pusch_config.precoding = "codebook"
            pusch_config.tpmi = 1
        else:
            pusch_config.precoding = "non-codebook"

        pusch_config.dmrs.dmrs_port_set = list(range(self._num_layers))
        pusch_config.dmrs.config_type = 1
        pusch_config.dmrs.length = 1
        pusch_config.dmrs.additional_position = 1
        pusch_config.dmrs.num_cdm_groups_without_data = 2
        pusch_config.tb.mcs_index = self._mcs_index
        pusch_config.tb.mcs_table = self._mcs_table

        # Store config for reference
        self._pusch_config = pusch_config

        # Create PUSCHTransmitter
        self._pusch_transmitter = PUSCHTransmitter(pusch_config, output_domain=self._domain)

        # Create PUSCHReceiver
        # rx_tx_association: each RX receives from all TXs
        # For our case: 1 RX, 1 TX -> shape [1, 1] (processing each RX link independently)
        num_rx = 1  # Single RX per model (we create separate models for each RX)
        rx_tx_association = np.ones([num_rx, self._num_tx], bool)
        stream_management = StreamManagement(rx_tx_association, self._num_layers)

        assert detector in ["lmmse", "kbest"], "Unsupported MIMO detector"
        if detector == "lmmse":
            mimo_detector = LinearDetector(
                equalizer="lmmse",
                output="bit",
                demapping_method="maxlog",
                resource_grid=self._pusch_transmitter.resource_grid,
                stream_management=stream_management,
                constellation_type="qam",
                num_bits_per_symbol=pusch_config.tb.num_bits_per_symbol
            )
        elif detector == "kbest":
            mimo_detector = KBestDetector(
                output="bit",
                num_streams=self._num_tx * self._num_layers,
                k=64,
                resource_grid=self._pusch_transmitter.resource_grid,
                stream_management=stream_management,
                constellation_type="qam",
                num_bits_per_symbol=pusch_config.tb.num_bits_per_symbol
            )

        if self._perfect_csi:
            self._pusch_receiver = PUSCHReceiver(
                self._pusch_transmitter,
                mimo_detector=mimo_detector,
                input_domain=self._domain,
                channel_estimator="perfect"
            )
        else:
            self._pusch_receiver = PUSCHReceiver(
                self._pusch_transmitter,
                mimo_detector=mimo_detector,
                input_domain=self._domain
            )

        # Configure the OFDM channel with the ray-traced CIR
        self._channel = OFDMChannel(
            self._channel_model,
            self._pusch_transmitter.resource_grid,
            normalize_channel=True,
            return_channel=True
        )

    @property
    def resource_grid(self):
        """Return the resource grid from the transmitter."""
        return self._pusch_transmitter.resource_grid

    def __call__(self, batch_size, ebno_db):
        """Run one forward pass of the PUSCH transmission.

        Compatible with PlotBER.simulate() - returns only bits.
        Use call_with_channel_estimate() to also get channel estimates.

        Returns
        -------
        b : torch.Tensor
            Transmitted information bits
        b_hat : torch.Tensor
            Decoded information bits
        """
        # Generate transmitted signal and info bits
        x, b = self._pusch_transmitter(batch_size)

        # Compute noise power from Eb/No
        no = ebnodb2no(
            ebno_db,
            self._pusch_transmitter._num_bits_per_symbol,
            self._pusch_transmitter._target_coderate,
            self._pusch_transmitter.resource_grid
        )

        # Apply channel (returns received signal and channel response)
        y, h = self._channel(x, no)

        # Decode at receiver
        if self._perfect_csi:
            b_hat = self._pusch_receiver(y, no, h)
        else:
            b_hat = self._pusch_receiver(y, no)

        return b, b_hat

    def call_with_channel_estimate(self, batch_size, ebno_db):
        """Run one forward pass and return channel estimates.

        Returns
        -------
        b : torch.Tensor
            Transmitted information bits
        b_hat : torch.Tensor
            Decoded information bits (None if perfect_csi=False to avoid detector compatibility issues)
        h : torch.Tensor
            Perfect channel (ground truth from ray tracing)
        h_hat : torch.Tensor
            Channel estimate (equals h if perfect_csi=True)
        """
        # Generate transmitted signal and info bits
        x, b = self._pusch_transmitter(batch_size)

        # Compute noise power from Eb/No
        no = ebnodb2no(
            ebno_db,
            self._pusch_transmitter._num_bits_per_symbol,
            self._pusch_transmitter._target_coderate,
            self._pusch_transmitter.resource_grid
        )

        # Apply channel (returns received signal and channel response)
        y, h = self._channel(x, no)

        # Decode at receiver and get channel estimate
        if self._perfect_csi:
            b_hat = self._pusch_receiver(y, no, h)
            h_hat = h  # Perfect CSI means estimate equals true channel
        else:
            # Get channel estimate from the receiver's internal estimator
            # Note: We only extract h_hat here for range-Doppler processing.
            # Full decoding is skipped to avoid LinearDetector compatibility issues
            # with err_var parameter in some Sionna versions.
            h_hat, err_var = self._pusch_receiver._channel_estimator(y, no)
            b_hat = None  # Skip decoding - not needed for radar processing

        return b, b_hat, h, h_hat

    def create_ofdm_channel(self, channel_model, sub_batch_size=None, *, normalize_channel=True):
        """Pre-create an OFDMChannel for a given channel_model.

        Call once per RX before the Monte Carlo loop, then pass the result to
        ``channel_estimate_from_signal(ofdm_channel=…)`` to avoid rebuilding
        the Keras layer chain on every trial.

        Parameters
        ----------
        channel_model : sionna.phy.channel.CIRDataset
            Channel model (CIR dataset) for this RX link.
        sub_batch_size : int, optional
            Sub-batch size of the caller's estimate. If set, it is also written
            to ``channel_model.batch_size``.
        normalize_channel : bool, optional
            Whether the channel is normalized to unit energy per resource
            element. Pass ``False`` for an SRS estimate given a noise power
            ``no``, which applies the channel unnormalized. Default ``True``.

        Returns
        -------
        ofdm_channel : OFDMChannel
            Channel that returns the channel frequency response along with the
            received signal.
        """
        if sub_batch_size is not None:
            if hasattr(channel_model, "batch_size") and channel_model.batch_size is not None:
                channel_model.batch_size = sub_batch_size
        return OFDMChannel(
            channel_model,
            self._pusch_transmitter.resource_grid,
            normalize_channel=normalize_channel,
            return_channel=True,
        )

    def channel_estimate_from_signal(self, x, ebno_db, channel_model, sub_batch_size=None,
                                     ofdm_channel=None):
        """Run channel and LMMSE estimator for a given channel model using pre-generated signal x.

        Use this to avoid recreating PUSCHModel per RX: create one model, generate x once
        with _pusch_transmitter(batch_size), then call this for each RX's channel_model.
        Call cir_generator.reset() for that RX before each call so CIR is deterministic.

        For large antenna counts (e.g. 8x8), set sub_batch_size=2 (or 3) to avoid OOM in
        OFDMChannel's cir_to_ofdm_channel (the h*e tensor is batch * num_rx_ant * num_paths
        * symbols * subcarriers * 8 bytes; 10*64*224*14*3276*8 ~ 52 GiB exceeds 40 GB GPUs).

        Parameters
        ----------
        x : torch.Tensor
            Transmitted OFDM signal from _pusch_transmitter(batch_size), freq domain.
        ebno_db : float
            Eb/N0 in dB for noise level.
        channel_model : sionna.phy.channel.CIRDataset
            Channel model (CIR dataset) for this RX link.
        sub_batch_size : int, optional
            If set, process x in sub-batches to reduce peak GPU memory (e.g. 2 for 8x8 RX).
        ofdm_channel : OFDMChannel, optional
            Pre-created channel from ``create_ofdm_channel``.  When provided the
            method reuses it instead of constructing a new one each call, which
            eliminates the dominant per-trial overhead in Monte Carlo loops.

        Returns
        -------
        h : torch.Tensor
            True channel (batch, num_rx, num_rx_ant, num_tx, num_tx_ant, symbols, subcarriers).
        h_hat : torch.Tensor
            LMMSE channel estimate, same shape.
        """
        no = ebnodb2no(
            ebno_db,
            self._pusch_transmitter._num_bits_per_symbol,
            self._pusch_transmitter._target_coderate,
            self._pusch_transmitter.resource_grid,
        )
        batch_size = int(x.shape[0])
        if sub_batch_size is None or sub_batch_size >= batch_size:
            if ofdm_channel is None:
                channel = OFDMChannel(
                    channel_model,
                    self._pusch_transmitter.resource_grid,
                    normalize_channel=True,
                    return_channel=True,
                )
            else:
                channel = ofdm_channel
            y, h = channel(x, no)
            h_hat, _ = self._pusch_receiver._channel_estimator(y, no)
            return h, h_hat
        # Sub-batch to stay under GPU memory (OFDMChannel builds a huge h*e tensor).
        # CIRDataset ignores the batch_size argument and always returns next(iter); the
        # iterator is built with a fixed batch size at construction. So we must set
        # channel_model.batch_size to sub_batch_size so each next() returns a small batch.
        #
        # IMPORTANT: reuse a single OFDMChannel (not one per sub-batch) and immediately
        # move each result to numpy so only a single sub-batch's tensors live on the GPU
        # at any time.  Accumulating GPU tensors across iterations caused OOM / illegal-
        # address crashes even though batch sizes looked small.
        if ofdm_channel is None:
            original_batch = getattr(channel_model, "batch_size", None)
            if hasattr(channel_model, "batch_size") and original_batch is not None:
                channel_model.batch_size = sub_batch_size
            try:
                channel = OFDMChannel(
                    channel_model,
                    self._pusch_transmitter.resource_grid,
                    normalize_channel=True,
                    return_channel=True,
                )
            except Exception:
                if original_batch is not None:
                    channel_model.batch_size = original_batch
                raise
        else:
            channel = ofdm_channel
            original_batch = None
        try:
            h_parts = []
            h_hat_parts = []
            for start in range(0, batch_size, sub_batch_size):
                x_sub = x[start : start + sub_batch_size]
                # CIRDataset always yields exactly channel_model.batch_size samples.
                # The final chunk can be smaller (batch_size % sub_batch_size), so
                # resize the CIR batch to match x_sub or ApplyOFDMChannel fails.
                if (hasattr(channel_model, "batch_size")
                        and int(channel_model.batch_size) != int(x_sub.shape[0])):
                    channel_model.batch_size = int(x_sub.shape[0])
                y_sub, h_sub = channel(x_sub, no)
                h_hat_sub, _ = self._pusch_receiver._channel_estimator(y_sub, no)
                h_parts.append(h_sub.detach().cpu().numpy())
                h_hat_parts.append(h_hat_sub.detach().cpu().numpy())
                del y_sub, h_sub, h_hat_sub
            h = torch.as_tensor(np.concatenate(h_parts, axis=0)).to(
                dtype=torch.complex64, device=x.device)
            h_hat = torch.as_tensor(np.concatenate(h_hat_parts, axis=0)).to(
                dtype=torch.complex64, device=x.device)
            return h, h_hat
        finally:
            if original_batch is not None:
                channel_model.batch_size = original_batch

    def channel_estimate_from_cir(self, x, ebno_db, a, tau, sub_batch_size=None):
        """Apply channel from raw CIR tensors and return LMMSE estimate.

        Bypasses CIRGenerator, UnshuffledCIRDataset, and OFDMChannel entirely
        by calling ``cir_to_ofdm_channel`` directly and reusing the
        ``ApplyOFDMChannel`` / ``_channel_estimator`` instances that were
        created once in ``__init__``.

        Parameters
        ----------
        x : torch.Tensor
            Transmitted OFDM signal, [num_slots, num_tx, num_tx_ant,
            num_ofdm_symbols, fft_size].
        ebno_db : float
            Eb/N0 in dB.
        a : torch.Tensor
            Path coefficients from ray tracing,
            [num_rx, num_rx_ant, num_tx, num_tx_ant, num_paths, num_time_steps].
            ``num_time_steps`` must equal ``num_slots * symbols_per_slot``.
        tau : torch.Tensor
            Path delays [s], [num_rx, num_tx, num_paths].
        sub_batch_size : int, optional
            Process in sub-batches to limit GPU memory.

        Returns
        -------
        h_hat : torch.Tensor
            LMMSE channel estimate, [num_slots, num_rx, num_rx_ant,
            num_tx, num_tx_ant, symbols_per_slot, fft_size].
        """
        rg = self._pusch_transmitter.resource_grid
        device = x.device
        frequencies = subcarrier_frequencies(
            rg.fft_size, rg.subcarrier_spacing, device=str(device))
        symbols_per_slot = rg.num_ofdm_symbols

        no = ebnodb2no(
            ebno_db,
            self._pusch_transmitter._num_bits_per_symbol,
            self._pusch_transmitter._target_coderate,
            rg,
        )

        a = torch.as_tensor(a).to(dtype=torch.complex64, device=device)
        tau = torch.as_tensor(tau).to(dtype=torch.float32, device=device)

        num_slots = int(x.shape[0])

        # Reshape time dim -> [slot, symbols_per_slot] then move slot to batch
        a_r = a.reshape(*a.shape[:-1], num_slots, symbols_per_slot)
        # a_r: [num_rx, num_rx_ant, num_tx, num_tx_ant, num_paths,
        #       num_slots, symbols_per_slot]
        a_batched = a_r.permute(5, 0, 1, 2, 3, 4, 6)
        # a_batched: [num_slots, num_rx, num_rx_ant, num_tx, num_tx_ant,
        #             num_paths, symbols_per_slot]
        a_batched = a_batched.contiguous()

        tau_batched = tau.unsqueeze(0).repeat(num_slots, 1, 1, 1)

        apply_ch = self._channel._apply_channel
        estimator = self._pusch_receiver._channel_estimator

        if sub_batch_size is None or sub_batch_size >= num_slots:
            h_freq = cir_to_ofdm_channel(frequencies, a_batched, tau_batched,
                                         normalize=True)
            y = apply_ch(x, h_freq, no)
            h_hat, _ = estimator(y, no)
            return h_hat

        h_hat_parts = []
        for start in range(0, num_slots, sub_batch_size):
            end = min(start + sub_batch_size, num_slots)
            a_sub = a_batched[start:end]
            tau_sub = tau_batched[start:end]
            x_sub = x[start:end]

            h_freq_sub = cir_to_ofdm_channel(frequencies, a_sub, tau_sub,
                                             normalize=True)
            y_sub = apply_ch(x_sub, h_freq_sub, no)
            h_hat_sub, _ = estimator(y_sub, no)
            h_hat_parts.append(h_hat_sub.detach().cpu().numpy())
            del h_freq_sub, y_sub, h_hat_sub

        return torch.as_tensor(np.concatenate(h_hat_parts, axis=0)).to(
            dtype=torch.complex64, device=device)


class SRSModel(PUSCHModel):
    """5G NR sensing front-end that estimates the channel from SRS instead of DMRS.

    ``SRSModel`` reuses the full :class:`PUSCHModel` transmitter/receiver/channel
    setup (so every slot still carries realistic PUSCH data + DMRS), but

    1. injects a 3GPP Sounding Reference Signal (Zadoff-Chu on a comb of tones)
       onto a single OFDM symbol of the transmitted grid, and
    2. estimates the channel by least-squares despreading of *only* that SRS
       symbol, ``H[m] = Y[sc_on(m)] * conj(X[m])`` (``|X| = 1`` so LS = matched
       filter), exactly like the live ``isac_rd_model`` path.

    The SRS pilot definition is shared with the live pipeline via
    :func:`aerial_isac.sensing.srs_pilot.build_srs_sequence`, and range-Doppler runs in the
    same comb layout (``freq_centered=False``), so the sensing output matches the
    deployed testbed rather than the DMRS wideband snapshot.

    Unlike :class:`PUSCHModel`, whose channel-estimation methods return the dense
    ``[..., num_ofdm_symbols, fft_size]`` grid, ``SRSModel`` returns comb CSI
    shaped ``[num_rx_ant, num_slots, M_sc]`` (one slow-time sample per slot).

    Parameters
    ----------
    All :class:`PUSCHModel` parameters, plus:
    srs_config_idx : int, optional
        SRS bandwidth configuration ``c_SRS`` (default: 61).
    srs_comb_size : int, optional
        SRS transmission comb ``K_TC`` (default: 2).
    srs_comb_offset : int, optional
        Comb offset ``k_TC`` (default: 0).
    srs_band_start_sc : int, optional
        First physical subcarrier of the SRS band ``k0`` (default: 0).
    srs_sequence_id : int, optional
        SRS sequence id ``n_ID`` (default: 40).
    srs_cyclic_shift : int, optional
        Cyclic shift ``n_CS`` (default: 0).
    srs_sym_idx : int, optional
        OFDM symbol index (within the slot) carrying the SRS (default: 13).
    """

    def __init__(self,
                 channel_model,
                 perfect_csi,
                 detector,
                 num_prb,
                 mcs_index=14,
                 mcs_table=1,
                 num_layers=1,
                 num_tx_ant=1,
                 subcarrier_spacing=30e3,
                 srs_config_idx=61,
                 srs_comb_size=2,
                 srs_comb_offset=0,
                 srs_band_start_sc=0,
                 srs_sequence_id=40,
                 srs_cyclic_shift=0,
                 srs_sym_idx=13):
        super().__init__(
            channel_model=channel_model,
            perfect_csi=perfect_csi,
            detector=detector,
            num_prb=num_prb,
            mcs_index=mcs_index,
            mcs_table=mcs_table,
            num_layers=num_layers,
            num_tx_ant=num_tx_ant,
            subcarrier_spacing=subcarrier_spacing,
        )

        self._srs_config_idx = srs_config_idx
        self._srs_comb_size = srs_comb_size
        self._srs_comb_offset = srs_comb_offset
        self._srs_band_start_sc = srs_band_start_sc
        self._srs_sequence_id = srs_sequence_id
        self._srs_cyclic_shift = srs_cyclic_shift

        fft_size = self._pusch_transmitter.resource_grid.fft_size
        num_ofdm_symbols = self._pusch_transmitter.resource_grid.num_ofdm_symbols
        if not (0 <= int(srs_sym_idx) < num_ofdm_symbols):
            raise ValueError(
                f"srs_sym_idx {srs_sym_idx} out of range [0,{num_ofdm_symbols})")
        self._srs_sym_idx = int(srs_sym_idx)

        # Build the SRS Zadoff-Chu sequence and its physical comb subcarriers.
        # Same primitive the live ISAC path and trace exporter use.
        x_srs, sc_on = build_srs_sequence(
            config_idx=self._srs_config_idx,
            sequence_id=self._srs_sequence_id,
            comb_size=self._srs_comb_size,
            comb_offset=self._srs_comb_offset,
            cyclic_shift=self._srs_cyclic_shift,
            band_start_sc=self._srs_band_start_sc,
            grid_sc=fft_size,
        )
        # Cache on CPU; moved to the signal's device lazily in the hot path.
        self._srs_x = torch.as_tensor(x_srs, dtype=torch.complex64)      # [M_sc]
        self._srs_sc_on = torch.as_tensor(sc_on, dtype=torch.long)       # [M_sc]
        self._srs_xconj = self._srs_x.conj()
        self.max_sc = int(self._srs_sc_on.numel())                       # M_sc

    # ---- SRS injection + LS despread ---------------------------------------

    def _inject_srs(self, x):
        """Overwrite one OFDM symbol of the TX grid with the SRS comb.

        Parameters
        ----------
        x : torch.Tensor
            Frequency-domain transmit grid,
            ``[num_slots, num_tx, num_tx_ant, num_ofdm_symbols, fft_size]``.

        Returns
        -------
        torch.Tensor
            Copy of ``x`` with symbol ``srs_sym_idx`` zeroed everywhere except
            the SRS comb tones, which carry the Zadoff-Chu sequence.
        """
        srs_x = self._srs_x.to(x.device, dtype=x.dtype)
        sc_on = self._srs_sc_on.to(x.device)
        x = x.clone()
        sym = x[..., self._srs_sym_idx, :]      # view into x: [.., fft_size]
        sym[...] = 0
        sym[..., sc_on] = srs_x                  # broadcast over leading dims
        return x

    def _ls_despread(self, y):
        """Least-squares channel estimate on the SRS symbol comb tones.

        Parameters
        ----------
        y : torch.Tensor
            Received grid,
            ``[num_slots, num_rx, num_rx_ant, num_ofdm_symbols, fft_size]``.

        Returns
        -------
        torch.Tensor
            Comb CSI ``[num_rx_ant, num_slots, M_sc]`` (one slow-time sample per
            slot), complex64. ``num_rx`` is assumed to be 1 (single RX link),
            consistent with :class:`PUSCHModel`.
        """
        sc_on = self._srs_sc_on.to(y.device)
        xconj = self._srs_xconj.to(y.device, dtype=y.dtype)
        # [num_slots, num_rx_ant, fft_size] for num_rx == 0 index.
        Y = y[:, 0, :, self._srs_sym_idx, :]
        H = Y.index_select(-1, sc_on) * xconj    # [num_slots, num_rx_ant, M_sc]
        # -> [num_rx_ant, num_slots, M_sc] slow-time CSI.
        return H.permute(1, 0, 2).to(torch.complex64).contiguous()

    # ---- memory-safe slot sub-batching -------------------------------------

    def _auto_sub_batch(self, batch_size, device, num_rx_ant, num_paths):
        """Pick a memory-safe slot sub-batch for the OFDM-channel path.

        ``cir_to_ofdm_channel`` materializes an intermediate of shape
        ``[batch, num_rx, num_rx_ant, num_tx, num_tx_ant, num_paths,
        num_symbols, fft_size]`` (complex64) *before* summing over paths, so
        peak memory scales linearly with the slot (batch) dimension.  For SRS
        the batch axis is the number of slow-time slots (often hundreds), so a
        full-batch call OOMs even with only a handful of antennas.  This bounds
        the per-call footprint to a fraction of free GPU memory.

        Returns ``batch_size`` unchanged on CPU (no CUDA OOM to guard against).
        """
        if device is None or getattr(device, "type", None) != "cuda":
            return int(batch_size)
        rg = self._pusch_transmitter.resource_grid
        # complex64 (8 bytes); ~4x for e + h*e + normalization/apply-channel.
        per_slot_bytes = (
            int(num_rx_ant) * int(num_paths)
            * int(rg.num_ofdm_symbols) * int(rg.fft_size) * 8 * 4
        )
        per_slot_bytes = max(1, per_slot_bytes)
        try:
            free_bytes, _ = torch.cuda.mem_get_info(device)
        except Exception:
            free_bytes = 8 * 1024 ** 3
        budget = int(free_bytes * 0.6)
        sub = max(1, budget // per_slot_bytes)
        return int(min(sub, batch_size))

    # ---- channel estimation (SRS variants) ---------------------------------

    def channel_estimate_from_signal(self, x, ebno_db, channel_model,
                                     sub_batch_size=None, ofdm_channel=None, no=None):
        """Apply the channel to an SRS-injected grid and LS-despread the SRS.

        Mirrors :meth:`PUSCHModel.channel_estimate_from_signal` but injects the
        SRS symbol before the channel and replaces the DMRS estimator with SRS
        LS despreading.

        Parameters
        ----------
        x : torch.Tensor
            Transmitted OFDM signal from _pusch_transmitter(batch_size), freq domain.
        ebno_db : float
            Eb/N0 in dB for noise level, with the channel normalized to unit
            energy per resource element. Unused when ``no`` is given.
        channel_model : sionna.phy.channel.CIRDataset
            Channel model (CIR dataset) for this RX link.
        sub_batch_size : int, optional
            If set, process x in sub-batches to reduce peak GPU memory. Without
            it or ``ofdm_channel``, it is chosen from the free GPU memory on a
            CUDA device.
        ofdm_channel : OFDMChannel, optional
            Pre-created channel from :meth:`create_ofdm_channel`, reused instead
            of constructing a new one each call. It keeps the normalization it
            was created with, so create it with ``normalize_channel=no is None``.
        no : float, optional
            Noise variance per resource element. If given, the channel is
            applied unnormalized, as the CIR gives it, so its gain is a link
            budget's.

        Returns
        -------
        h_comb : torch.Tensor
            Comb CSI ``[num_rx_ant, num_slots, M_sc]``, complex64.
        """
        normalize_channel = no is None
        if no is None:
            no = ebnodb2no(
                ebno_db,
                self._pusch_transmitter._num_bits_per_symbol,
                self._pusch_transmitter._target_coderate,
                self._pusch_transmitter.resource_grid,
            )
        x = self._inject_srs(x)
        batch_size = int(x.shape[0])
        # Auto-bound peak memory over the slot (batch) axis unless the caller
        # supplied an explicit size or a pre-built (pre-sized) OFDMChannel.
        if sub_batch_size is None and ofdm_channel is None:
            num_rx_ant = int(getattr(channel_model, "_num_rx_ant", 1) or 1)
            num_paths = int(getattr(channel_model, "_num_paths", 1) or 1)
            sub_batch_size = self._auto_sub_batch(
                batch_size, x.device, num_rx_ant, num_paths)
        if sub_batch_size is None or sub_batch_size >= batch_size:
            if ofdm_channel is None:
                channel = OFDMChannel(
                    channel_model,
                    self._pusch_transmitter.resource_grid,
                    normalize_channel=normalize_channel,
                    return_channel=True,
                )
            else:
                channel = ofdm_channel
            y, _ = channel(x, no)
            return self._ls_despread(y)

        # Sub-batch to bound GPU memory (see PUSCHModel for the rationale).
        if ofdm_channel is None:
            original_batch = getattr(channel_model, "batch_size", None)
            if hasattr(channel_model, "batch_size") and original_batch is not None:
                channel_model.batch_size = sub_batch_size
            try:
                channel = OFDMChannel(
                    channel_model,
                    self._pusch_transmitter.resource_grid,
                    normalize_channel=normalize_channel,
                    return_channel=True,
                )
            except Exception:
                if original_batch is not None:
                    channel_model.batch_size = original_batch
                raise
        else:
            channel = ofdm_channel
            original_batch = None
        try:
            h_comb_parts = []
            for start in range(0, batch_size, sub_batch_size):
                x_sub = x[start : start + sub_batch_size]
                # CIRDataset always yields exactly channel_model.batch_size samples.
                # The final chunk can be smaller (batch_size % sub_batch_size), so
                # resize the CIR batch to match x_sub or ApplyOFDMChannel fails with
                # "size of tensor a (N) must match ... b (M) at dimension 0".
                if (hasattr(channel_model, "batch_size")
                        and int(channel_model.batch_size) != int(x_sub.shape[0])):
                    channel_model.batch_size = int(x_sub.shape[0])
                y_sub, _ = channel(x_sub, no)
                # [num_rx_ant, sub_slots, M_sc]
                h_comb_sub = self._ls_despread(y_sub)
                h_comb_parts.append(h_comb_sub.detach().cpu().numpy())
                del y_sub, h_comb_sub
            # Concatenate along the slow-time (slot) axis.
            return torch.as_tensor(
                np.concatenate(h_comb_parts, axis=1)).to(
                    dtype=torch.complex64, device=x.device)
        finally:
            if original_batch is not None:
                channel_model.batch_size = original_batch

    def channel_estimate_from_cir(self, x, ebno_db, a, tau, sub_batch_size=None):
        """Apply the channel from raw CIR and LS-despread the SRS symbol.

        Mirrors :meth:`PUSCHModel.channel_estimate_from_cir` but injects the SRS
        symbol before the channel and replaces the DMRS estimator with SRS LS
        despreading.

        Returns
        -------
        h_comb : torch.Tensor
            Comb CSI ``[num_rx_ant, num_slots, M_sc]``, complex64.
        """
        rg = self._pusch_transmitter.resource_grid
        device = x.device
        frequencies = subcarrier_frequencies(
            rg.fft_size, rg.subcarrier_spacing, device=str(device))
        symbols_per_slot = rg.num_ofdm_symbols

        no = ebnodb2no(
            ebno_db,
            self._pusch_transmitter._num_bits_per_symbol,
            self._pusch_transmitter._target_coderate,
            rg,
        )

        x = self._inject_srs(x)

        a = torch.as_tensor(a).to(dtype=torch.complex64, device=device)
        tau = torch.as_tensor(tau).to(dtype=torch.float32, device=device)

        num_slots = int(x.shape[0])

        # Reshape time dim -> [slot, symbols_per_slot] then move slot to batch.
        a_r = a.reshape(*a.shape[:-1], num_slots, symbols_per_slot)
        a_batched = a_r.permute(5, 0, 1, 2, 3, 4, 6).contiguous()
        tau_batched = tau.unsqueeze(0).repeat(num_slots, 1, 1, 1)

        apply_ch = self._channel._apply_channel

        # Auto-bound peak memory over the slot (batch) axis when unset.
        if sub_batch_size is None:
            sub_batch_size = self._auto_sub_batch(
                num_slots, device, a_batched.shape[2], a_batched.shape[5])

        if sub_batch_size is None or sub_batch_size >= num_slots:
            h_freq = cir_to_ofdm_channel(frequencies, a_batched, tau_batched,
                                         normalize=True)
            y = apply_ch(x, h_freq, no)
            return self._ls_despread(y)

        h_comb_parts = []
        for start in range(0, num_slots, sub_batch_size):
            end = min(start + sub_batch_size, num_slots)
            a_sub = a_batched[start:end]
            tau_sub = tau_batched[start:end]
            x_sub = x[start:end]

            h_freq_sub = cir_to_ofdm_channel(frequencies, a_sub, tau_sub,
                                             normalize=True)
            y_sub = apply_ch(x_sub, h_freq_sub, no)
            h_comb_sub = self._ls_despread(y_sub)
            h_comb_parts.append(h_comb_sub.detach().cpu().numpy())
            del h_freq_sub, y_sub, h_comb_sub

        # Concatenate along the slow-time (slot) axis.
        return torch.as_tensor(np.concatenate(h_comb_parts, axis=1)).to(
            dtype=torch.complex64, device=device)
