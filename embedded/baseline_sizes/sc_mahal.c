#include <stdint.h>
#include "bm.h"
int score(const int8_t *x){int64_t tot=0;for(int i=0;i<D;i++){int32_t lin=0;for(int j=0;j<D;j++)lin+=(x[j]-mmu[0][j])*mpq[i][j];int64_t qq=((int64_t)lin*msc[0][i])>>14;tot+=qq*(x[i]-mmu[0][i]);}
if(tot<0)tot=0;int u=0;for(int i=0;i<NB-1;i++)if(mth[0][i]<=tot)u++;return u;}