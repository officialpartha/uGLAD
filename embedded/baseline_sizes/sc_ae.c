#include <stdint.h>
#include "bm.h"
int score(const int8_t *x){int32_t h[H];for(int i=0;i<H;i++){int32_t s=ab1[0][i];for(int j=0;j<D;j++)s+=x[j]*aw1[i][j];h[i]=s>0?(s>>7):0;}
int32_t rec[D];for(int j=0;j<D;j++){int32_t s=ab2[0][j];for(int i=0;i<H;i++)s+=h[i]*aw2[j][i];rec[j]=s>>7;}
int64_t err=0;for(int j=0;j<D;j++){int32_t e=x[j]-rec[j];err+=(int64_t)e*e;}
int u=0;for(int i=0;i<NB-1;i++)if(ath[0][i]<=err)u++;return u;}