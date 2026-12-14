/* Decodes length-prefixed raw Opus packets with libopus (float API) and
   writes interleaved stereo f32 PCM, or with a third argument "24" the
   int32 output of opus_decode24. Usage: refdec packets.bin out.f32 [24] */
#include <stdio.h>
#include <stdlib.h>
#include <opus.h>
int main(int argc, char **argv) {
  FILE *in = fopen(argv[1], "rb"), *out = fopen(argv[2], "wb");
  int err; OpusDecoder *d = opus_decoder_create(48000, 2, &err);
  unsigned char buf[1500*4]; float pcm[5760*2]; unsigned int len;
  static opus_int32 pcm24[5760*2]; int i24 = argc > 3;
  while (fread(&len, 4, 1, in) == 1) {
    if (len > sizeof buf || fread(buf, 1, len, in) != len) return 1;
    int n = i24 ? opus_decode24(d, buf, len, pcm24, 5760, 0) : opus_decode_float(d, buf, len, pcm, 5760, 0);
    if (n < 0) { n = opus_packet_get_nb_samples(buf, len, 48000); if (n < 0) continue; for (int i = 0; i < 2*n; i++) pcm[i] = 0, pcm24[i] = 0; }
    if (i24) fwrite(pcm24, sizeof *pcm24, n*2, out); else fwrite(pcm, sizeof(float), n*2, out);
  }
  opus_decoder_destroy(d); fclose(out); return 0;
}
