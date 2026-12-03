# SILK/hybrid frames chosen by libopus 1.6.1 (OPUS_APPLICATION_AUDIO)

Settings: 20 ms frames, complexity 10, VBR, full corpus items (`tools/mode_report.py`). Cells give the share of SILK (S) and hybrid (H) packets in percent; `·` means all packets are CELT, which Phase 6 already matches byte for byte.


## Mono

| item | 8k | 12k | 16k | 24k | 32k | 48k | 64k | 96k | 128k | 160k | 256k |
|---|---|---|---|---|---|---|---|---|---|---|---|
| speech_01 | S100 | S100 | H100 | H100 | H100 | H100 | · | · | · | · | · |
| speech_02 | S100 | S100 | H100 | H100 | H100 | H100 | · | · | · | · | · |
| speech_03 | S100 | S100 | H100 | H100 | H100 | H100 | · | · | · | · | · |
| speech_04 | S100 | S100 | H100 | H100 | H100 | H100 | · | · | · | · | · |
| speech_05 | S100 | S100 | H100 | H100 | H100 | H100 | · | · | · | · | · |
| speech_06 | S100 | S100 | H100 | H100 | H100 | H100 | · | · | · | · | · |
| sqam_11_doublebass | S100 | S21 H79 | H2 | H1 | H1 | · | · | · | · | · | · |
| sqam_27_castanets | S100 | S38 H62 | H6 | H3 | H2 | · | · | · | · | · | · |
| sqam_31_cymbal | S100 | H100 | H6 | H4 | H3 | · | · | · | · | · | · |
| sqam_35_glockenspiel | S100 | S15 H85 | H6 | H3 | H2 | · | · | · | · | · | · |
| sqam_40_harpsichord | S100 | S12 H88 | H2 | H1 | H1 | · | · | · | · | · | · |
| sqam_60_piano_schubert | S100 | S19 H81 | H2 | H1 | H1 | · | · | · | · | · | · |
| sqam_63_soloists_verdi | S100 | S23 H77 | H3 | H2 | H2 | · | · | · | · | · | · |
| sqam_65_orchestra_strauss | S100 | S99 H1 | H34 | H32 | H32 | H32 | · | · | · | · | · |
| sqam_69_abba | S100 | S86 H14 | H3 | H1 | H1 | · | · | · | · | · | · |
| sqam_70_eddie_rabbitt | S100 | S69 H31 | H5 | H3 | H3 | · | · | · | · | · | · |

## Stereo

| item | 8k | 12k | 16k | 24k | 32k | 48k | 64k | 96k | 128k | 160k | 256k |
|---|---|---|---|---|---|---|---|---|---|---|---|
| speech_01 | S100 | S100 | H100 | H100 | H100 | H100 | · | · | · | · | · |
| speech_02 | S100 | S100 | H100 | H100 | H100 | H100 | · | · | · | · | · |
| speech_03 | S100 | S100 | H100 | H100 | H100 | H100 | · | · | · | · | · |
| speech_04 | S100 | S100 | H100 | H100 | H100 | H100 | · | · | · | · | · |
| speech_05 | S100 | S100 | H100 | H100 | H100 | H100 | · | · | · | · | · |
| speech_06 | S100 | S100 | H100 | H100 | H100 | H100 | · | · | · | · | · |
| sqam_11_doublebass | S100 | S21 H79 | H3 | H1 | H1 | · | · | · | · | · | · |
| sqam_27_castanets | S100 | S38 H62 | H6 | H3 | H3 | · | · | · | · | · | · |
| sqam_31_cymbal | S100 | H100 | H5 | H4 | H3 | · | · | · | · | · | · |
| sqam_35_glockenspiel | S100 | H100 | H6 | H3 | · | · | · | · | · | · | · |
| sqam_40_harpsichord | S100 | S12 H88 | H2 | H1 | H1 | · | · | · | · | · | · |
| sqam_60_piano_schubert | S100 | S19 H81 | H2 | H1 | H1 | · | · | · | · | · | · |
| sqam_63_soloists_verdi | S100 | S20 H80 | H3 | H2 | H2 | · | · | · | · | · | · |
| sqam_65_orchestra_strauss | S100 | S99 H1 | H33 | H32 | H32 | · | · | · | · | · | · |
| sqam_69_abba | S100 | S85 H15 | H3 | H1 | H1 | · | · | · | · | · | · |
| sqam_70_eddie_rabbitt | S100 | S68 H32 | H5 | H3 | H3 | · | · | · | · | · | · |

## Highest bitrate with any SILK/hybrid packet

- mono: 48 kb/s
- stereo: 48 kb/s

## Notes

- Speech: SILK at 8–12 kb/s, hybrid at 16–48 kb/s, CELT from 64 kb/s.
- Music at 16–32 kb/s: the few percent of hybrid packets come in one run near
  the start (castanets, 32 kb/s mono: packets 28–50 of 1000). That is where
  the voice/music estimate is still settling. So for almost every music file
  at these rates, oxopus stops with `Unsupported` about 0.5 s in. Strauss
  (orchestra) also switches to hybrid later (about 32%, up to 48 kb/s mono).
- From 64 kb/s up (opusenc's default range for stereo music), every corpus
  item is all-CELT, so Phase 6 covers it. 8–12 kb/s is mostly SILK for every item.
- Phase 8 targets, by size: hybrid for 16–48 kb/s (speech and the music
  start-up run), then SILK-only for 8–12 kb/s.
