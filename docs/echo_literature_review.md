# Project Echo — Orca (*Orcinus orca*) Literature Synthesis & Ingestion Plan

Compiled from 10 independent literature and open-data research tracks (Dec 21, 2026). Project **Echo** operates strictly on **existing open-source data** (`no live playback`, `no field permits required`).

## 1. Priority Datasets to Ingest First

| Dataset | Scale / Rate | Format | License / Access | Source |
| :--- | :--- | :--- | :--- | :--- |
| **Orcasound AWS Open Data** | Continuous S3 archives (`acoustic-sandbox`, `archive-orcasound-net`) | WAV / FLAC | Zero-auth S3 HTTPS | `https://registry.opendata.aws/orcasound/` |
| **Dalhousie Orca/Non-Orca (2025)** | 9,600 × 3 s clips (8.0 h, 3.5 GB, 64 kHz) | WAV folders (`srkw`/`hb`/`neg`) | **CC BY 4.0** (data), **MIT** (code) | `https://zenodo.org/records/15390884` (`10.5281/zenodo.15390884`) |
| **DCLDE 2027 (ex-2026) / HALLO / Sci. Data 2025** | >225k boxes, 1.6 TB (23 sites, 2013–2023, 48/96 kHz) | Detection CSV + raw audio | Free NOAA GCS + cite (paper CC BY-NC-ND 4.0) | `10.25921/15ey-mh50` / `10.1038/s41597-025-05281-5` |
| **DORI-SRKW (Hugging Face)** | `DORI-Orcasound`, `DORI-ONC`, `DORI-OOI`, `ONC-Benchmark` | HF audio datasets | Check per-dataset HF card | `https://huggingface.co/DORI-SRKW` |
| **Wellard et al. (2020) Antarctic Type C** | 28 call types, 9 encounters (Ross Sea) | Dryad open archive | Open | `10.5061/dryad.37pvmcvfr` |
| **Schucker et al. (2023) Norway** | 16 files, 7h 37m (62.8 GB, Jan 2023) | Continuous field audio | Open | `https://zenodo.org/records/7657352` |
| **Gulf of Alaska PAM Calls (Rice et al. 2023)** | Ecotype-grouped call examples | Dryad | Open | `10.6076/D1VS3R` |
| **NOAA SanctSound OC01_01** | Mar–Jul 2019 (3 ecotypes) | Triton logs + GCS | Public federal | `10.25921/zs6p-7p27` |

**Note:** DCLDE 2026 killer whale evaluation was shifted to **DCLDE 2027** (eval set due 2027). Do **not** confuse `ratschlab/DeepSpot` (spatial transcriptomics) with bioacoustics.

## 2. Core Peer-Reviewed Papers by Pillar

### A. Discrete Call Catalogs, Dialects & Biphonation
- **Ford (1987)** — *Can. Data Rep. Fish. Aquat. Sci.* 633 (`https://waves-vagues.dfo-mpo.gc.ca/Library/103362.pdf`): Baseline catalog of **77 discrete call types, 37 subtypes** across BC residents (S/N-calls) and transients.
- **Ford (1989)** — *Can. J. Zool.* 67(3):727–745 (`doi:10.1139/z89-105`): Structural modulation and call-rate shifts track pod affiliation and behavioral state.
- **Ford (1991)** — *Can. J. Zool.* 69(6):1454–1483 (`doi:10.1139/z91-206`): Pods use **7–17** (mean 10.7) discrete call types persisting >25 yr.
- **Yurk et al. (2002)** — *Anim. Behav.* 63(6):1103–1119 (`doi:10.1006/anbe.2002.3012`): Vocal clans align with monomorphic mtDNA haplotypes.
- **Miller (2002)** — *Behav. Ecol. Sociobiol.* 52:262–270 (`doi:10.1007/s00265-002-0508-9`): Omnidirectional LFC + forward-beamed HFC (~11–13 dB higher moving toward receiver).
- **Miller, Samarra & Perthuison (2007)** — *JASA* 121(6):3932–3937 (`doi:10.1121/1.2722056`): LFC h2/h1 separates adult sex; HFC/LFC tracks heading.
- **Brown (2008)** — *JASA* 123(5):2875–2883 (`doi:10.1121/1.2890745`): DFT/FFT math for pulse-train sidebands and biphonation.
- **Filatova (2020)** — *PLoS ONE* 15(7):e0236749 (`doi:10.1371/journal.pone.0236749`): Independent LFC/HFC variation aids family recognition under low-frequency noise masking (open S1/S2 XLSX tables).
- **Filatova (2026)** — *Mar. Mamm. Sci.* (`doi:10.1111/mms.70135`): Applying ANIMAL-SPOT to killer whale call-type ID.

### B. Deep Learning & Foundation Models (2022–2026)
- **Bergler et al. (2019)** — *ORCA-SPOT*, *Sci. Rep.* 9:10997 (`doi:10.1038/s41598-019-47335-w`): 44.1 kHz, FFT=4096, hop=441, 95.2% AUC baseline.
- **Bergler et al. (2020)** — *ORCA-CLEAN*, *Interspeech 2020* (`doi:10.21437/Interspeech.2020-1316`).
- **Bergler et al. (2021)** — *ORCA-SLANG*, *Interspeech 2021* (`doi:10.21437/Interspeech.2021-616`): Unsupervised sub-call motif clustering.
- **Bergler et al. (2023)** — *ANIMAL-SPOT*, *Comput. Speech Lang.* 81:101519.
- **Hauer et al. (2023)** — *ORCA-SPY*, *Sci. Rep.* 13:11106 (`doi:10.1038/s41598-023-38132-7`): Detection, classification, localization (25× real-time, evaluated down to −14.2 dB SNR).
- **Barnhill et al. (2024)** — *ANIMAL-CLEAN*, *Interspeech 2024*: Noise2Noise spectrogram denoising.
- **Robinson et al. (2025)** — *NatureLM-audio*, ICLR 2025 (BEATs + Llama-3.1-8B-Instruct, CC-BY-NC-SA; 16 kHz cap).
- **van Merriënboer et al. (2025/2026)** — *Perch 2.0*, `arXiv:2508.04665v2` (Apache-2.0 encoder, strong transfer on marine benchmarks).
- **Earth Species Project (2025–2026)** — `AVEX / ESP-AVES2` (`CC-BY-NC-SA`) and *NatureLM-audio 2.0* (Nov 2026).

### C. Behavioral Context, Exchanges & Information Theory
- **Thomsen et al. (2002)** — *Naturwissenschaften* 89(9):404–407 (`doi:10.1007/s00114-002-0351-x`): No 1:1 call-to-behavior code; whales shift *rates* across foraging, traveling, resting, and socializing.
- **Miller et al. (2004)** — *Anim. Behav.* 67(6):1099–1107 (`doi:10.1016/j.anbehav.2003.06.017`): Synchronized intragroup exchanges (≤5 s) with call-type matching far above chance (*p* < 0.0001).
- **Deecke et al. (2005)** — *Anim. Behav.* 69:395–405 (`doi:10.1016/j.anbehav.2004.04.014`): Mammal-eating transients stay silent while foraging (median pulsed-call rate = 0).
- **Nousek et al. (2006)** — *Biol. Lett.* 2:481–484 (`doi:10.1098/rsbl.2006.0517`) & **Brown et al. (2010)** — *JASA* 128(3):EL93–EL98 (`doi:10.1121/1.3462232`): Individual signatures persist inside shared call types.
- **Wright et al. (2021)** — *Mar. Mamm. Sci.* 37(4):1428–1453 (`doi:10.1111/mms.12836`): Buzzes & prey-handling acoustics tied to salmon pursuit/sharing.
- **Selbmann et al. (2023)** — *Sci. Rep.* 13:21771 (`doi:10.1038/s41598-023-48349-1`): Non-random first-order Markov call transitions & 2–3-call clusters across 8,045 calls.
- **Youngblood (2025)** — *Sci. Adv.* (`doi:10.1126/sciadv.ads6014`): Across 16 cetaceans, killer whales show **neutral-to-positive Menzerath slopes** and lack strong Zipf's law of abbreviation (unlike humpbacks/blue whales).

### D. Vessel Noise Masking & DSP Thresholds (Salish Sea)
- **Holt et al. (2009)** — *JASA* (`doi:10.1121/1.3040028`): Lombard slope **~1 dB / 1 dB** background increase (98–123 dB re 1 µPa).
- **Holt et al. (2011)** — *JASA* 130(5):3100 (`doi:10.1121/1.3641446`): Across 763 calls, SL 135.0–175.7 dB rms re 1 µPa @ 1 m; slope 0.75 dB/dB.
- **Veirs et al. (2016)** — *PeerJ* (`doi:10.7717/peerj.1657`): Lime Kiln vessel noise peaks **~50 Hz** (+20–30 dB at 100–1,000 Hz; +5–13 dB at 10–96 kHz).
- **Echo DSP Filter Spec:** High-pass ship rejection at **800 Hz**, pulsed-call band **800 Hz–10 kHz**, whistle band **4–16 kHz**, click HF band **12–45 kHz** (when `sr >= 96 kHz`).

## 3. Open-Source Repositories to Integrate (License-Aware)
- **MIT (Core Safe):** `orcasound/orcahello` (renamed from `aifororcas-livesystem`), `kitzeslab/opensoundscape`, `kitzeslab/bioacoustics-model-zoo`, `earthspecies/alp-data`.
- **Isolate (GPLv3 / AGPL-3.0):** `ChristianBergler/ORCA-SPOT`, `ORCA-CLEAN`, `ORCA-SLANG`, `orcasound/orcanode`, `orcasound/orcadata`.
- **CC-BY-SA-4.0:** `ethz-tb/orcAI`.

## 4. Open Research Gap for Project Echo
No peer-reviewed study found in this sweep applies **higher-order n-gram entropy-rate estimation or modern neural sequence tokenization** directly to *O. orca* call sequences paired with behavioral metadata. Project Echo targets that exact gap using strictly bounded, non-anthropomorphic functional glossing (`anicorp_gloss_v1`).
