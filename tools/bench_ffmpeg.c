/* Decode-only timing of FFmpeg's native Opus decoder via libavcodec. */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include <libavcodec/avcodec.h>
static double now(void){struct timespec t;clock_gettime(CLOCK_MONOTONIC,&t);return t.tv_sec+t.tv_nsec*1e-9;}
int main(int argc,char**argv){
  FILE*in=fopen(argv[1],"rb"); fseek(in,0,SEEK_END); long sz=ftell(in); rewind(in);
  unsigned char*d=malloc(sz); if(fread(d,1,sz,in)!=(size_t)sz) return 1; int reps=argc>2?atoi(argv[2]):3;
  const AVCodec*codec=avcodec_find_decoder_by_name("opus"); double best=1e9; long samples=0;
  FILE*out=argc>3?fopen(argv[3],"wb"):NULL;
  for(int r=0;r<reps;r++){
    AVCodecContext*ctx=avcodec_alloc_context3(codec); ctx->sample_rate=48000; ctx->thread_count=1;
    av_channel_layout_default(&ctx->ch_layout,2);
    if(avcodec_open2(ctx,codec,NULL)<0) return 2;
    AVPacket*pkt=av_packet_alloc(); AVFrame*fr=av_frame_alloc(); long p=0; samples=0; double t=now();
    while(p+4<=sz){ unsigned len=*(unsigned*)(d+p); av_new_packet(pkt,len); memcpy(pkt->data,d+p+4,len);
      if(avcodec_send_packet(ctx,pkt)==0) while(avcodec_receive_frame(ctx,fr)==0){ samples+=fr->nb_samples;
        if(out&&r==0) for(int i=0;i<fr->nb_samples;i++){fwrite(&((float*)fr->data[0])[i],4,1,out);fwrite(&((float*)fr->data[1])[i],4,1,out);} }
      av_packet_unref(pkt); p+=4+len; }
    t=now()-t; if(t<best)best=t; av_frame_free(&fr); av_packet_free(&pkt); avcodec_free_context(&ctx); }
  if(out) fclose(out);
  printf("ffmpeg %.3f ms  (%.0fx realtime)\n",best*1e3,samples/48000.0/best); return 0; }
