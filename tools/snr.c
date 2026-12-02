#include <stdio.h>
#include <stdlib.h>
#include <math.h>
#include <string.h>
int main(int c,char**v){FILE*a=fopen(v[1],"rb"),*b=fopen(v[2],"rb");fseek(a,0,2);fseek(b,0,2);long na=ftell(a)/4,nb=ftell(b)/4;rewind(a);rewind(b);
 float*x=malloc(na*4),*y=malloc(nb*4);if(fread(x,4,na,a)!=na||fread(y,4,nb,b)!=nb)return 1;long n=na<nb?na:nb;double s=0,e=0;long ex=0;
 for(long i=0;i<n;i++){double d=(double)x[i]-y[i];s+=(double)y[i]*y[i];e+=d*d;if(memcmp(&x[i],&y[i],4)==0)ex++;}
 printf("len %ld vs ref %ld  exact %.2f%%  SNR %.1f dB\n",na,nb,100.0*ex/n,10*log10(s/(e>0?e:1e-300)));return 0;}
