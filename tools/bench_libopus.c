#include <stdio.h>
#include <stdlib.h>
#include <time.h>
#include <opus.h>
static double now(void){struct timespec t;clock_gettime(CLOCK_MONOTONIC,&t);return t.tv_sec+t.tv_nsec*1e-9;}
int main(int argc,char**argv){
  FILE*in=fopen(argv[1],"rb"); fseek(in,0,SEEK_END); long sz=ftell(in); rewind(in);
  unsigned char*d=malloc(sz); fread(d,1,sz,in); int reps=argc>2?atoi(argv[2]):20;
  float *pcm=malloc(sizeof(float)*5760*2); double best=1e9; long samples=0;
  for(int r=0;r<reps;r++){ int err; OpusDecoder*dec=opus_decoder_create(48000,2,&err); long p=0; samples=0; double t=now();
    while(p+4<=sz){ unsigned len=*(unsigned*)(d+p); int n=opus_decode_float(dec,d+p+4,len,pcm,5760,0); samples+=n; p+=4+len; }
    t=now()-t; if(t<best)best=t; opus_decoder_destroy(dec);}
  printf("%-5s %.3f ms  (%.0fx realtime)\n", argc>3?argv[3]:"c", best*1e3, samples/48000.0/best); return 0;}
