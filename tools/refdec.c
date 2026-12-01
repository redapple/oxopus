/* Decodes length-prefixed raw Opus packets with libopus (float API) and
   writes interleaved stereo f32 PCM. Usage: refdec packets.bin out.f32 */
#include <stdio.h>
#include <stdlib.h>
#include <opus.h>
int main(int argc, char **argv) {
  FILE *in = fopen(argv[1], "rb"), *out = fopen(argv[2], "wb");
  int err; OpusDecoder *d = opus_decoder_create(48000, 2, &err);
  unsigned char buf[1500*4]; float pcm[5760*2]; unsigned int len;
  while (fread(&len, 4, 1, in) == 1) {
    if (len > sizeof buf || fread(buf, 1, len, in) != len) return 1;
    int n = opus_decode_float(d, buf, len, pcm, 5760, 0);
    if (n < 0) { n = opus_packet_get_nb_samples(buf, len, 48000); if (n < 0) continue; for (int i = 0; i < 2*n; i++) pcm[i] = 0; }
    fwrite(pcm, sizeof(float), n*2, out);
  }
  opus_decoder_destroy(d); fclose(out); return 0;
}
