#include <stdint.h>
#include "bm.h"
int score(const int8_t *x){int64_t tot=0;for(int j=0;j<D;j++){int32_t e=x[j]-pmu[0][j];tot+=(int64_t)e*e;}
for(int r=0;r<NCC;r++){int32_t p=0;for(int j=0;j<D;j++)p+=(x[j]-pmu[0][j])*pvq[r][j];int64_t qq=((int64_t)psc[0][r]*p)>>7;tot-=qq*qq;}
if(tot<0)tot=0;int u=0;for(int i=0;i<NB-1;i++)if(pth[0][i]<=tot)u++;return u;}