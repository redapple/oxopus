/* ff_enc in.f32 ch bitrate reps [out.pkts]: FFmpeg native Opus encoder (experimental, CELT), 20 ms. */
#include <stdio.h>
#include <stdlib.h>
#include <time.h>
#include <libavcodec/avcodec.h>
#include <libavutil/opt.h>
static double now(void){struct timespec t;clock_gettime(CLOCK_MONOTONIC,&t);return t.tv_sec+t.tv_nsec*1e-9;}
int main(int argc,char**argv){
  if(argc<5) return 2;
  int ch=atoi(argv[2]), br=atoi(argv[3]), reps=atoi(argv[4]);
  FILE*f=fopen(argv[1],"rb"); if(!f) return 1; fseek(f,0,SEEK_END); long n=ftell(f)/(4*ch); rewind(f);
  float*pcm=malloc((size_t)n*ch*4); if(fread(pcm,4*ch,n,f)!=(size_t)n) return 1; fclose(f);
  const AVCodec*codec=avcodec_find_encoder_by_name("opus"); if(!codec) return 3;
  double best=1e9; long bytes=0;
  for(int r=0;r<reps;r++){
    AVCodecContext*c=avcodec_alloc_context3(codec);
    c->sample_rate=48000; c->sample_fmt=AV_SAMPLE_FMT_FLTP; c->bit_rate=br; c->thread_count=1;
    c->strict_std_compliance=FF_COMPLIANCE_EXPERIMENTAL;
    av_channel_layout_default(&c->ch_layout,ch);
    av_opt_set(c->priv_data,"opus_delay","20",0);
    if(avcodec_open2(c,codec,NULL)<0) return 4;
    AVFrame*fr=av_frame_alloc(); AVPacket*pkt=av_packet_alloc();
    fr->nb_samples=c->frame_size; fr->format=c->sample_fmt; fr->sample_rate=48000;
    av_channel_layout_copy(&fr->ch_layout,&c->ch_layout);
    if(av_frame_get_buffer(fr,0)<0) return 5;
    FILE*o=(r==0&&argc>5)?fopen(argv[5],"wb"):NULL;
    bytes=0; double t=now();
    for(long p=0;;p+=c->frame_size){
      int last=p+c->frame_size>n;
      if(!last){ if(av_frame_make_writable(fr)<0) return 5;
        for(int k=0;k<ch;k++) for(int i=0;i<c->frame_size;i++) ((float*)fr->data[k])[i]=pcm[(p+i)*ch+k];
        fr->pts=p; }
      if(avcodec_send_frame(c,last?NULL:fr)<0) return 6;
      while(avcodec_receive_packet(c,pkt)==0){
        bytes+=pkt->size; if(o){unsigned l=pkt->size; fwrite(&l,4,1,o); fwrite(pkt->data,1,l,o);}
        av_packet_unref(pkt); }
      if(last) break;
    }
    t=now()-t; if(t<best)best=t; if(o)fclose(o);
    av_frame_free(&fr); av_packet_free(&pkt); avcodec_free_context(&c);
  }
  printf("%.1f ms %.0fx %ld B\n",best*1e3,n/48000.0/best,bytes); return 0; }
