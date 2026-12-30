#include <stdint.h>
#include "bm.h"
static int32_t isq(int64_t n){int64_t x=n,c=0,dd=1LL<<62;while(dd>x)dd>>=2;while(dd){if(x>=c+dd){x-=c+dd;c=(c>>1)+dd;}else c>>=1;dd>>=2;}return (int32_t)c;}
int score(const int8_t *x){int32_t bd=1<<30;for(int k=0;k<KK;k++){int64_t s=0;for(int j=0;j<D;j++){int32_t e=x[j]-mcq[k][j];s+=(int64_t)e*e;}int32_t dd=isq(s);if(dd<bd)bd=dd;}
int u=0;for(int i=0;i<NB-1;i++)if(kth[0][i]<=bd)u++;return u;}