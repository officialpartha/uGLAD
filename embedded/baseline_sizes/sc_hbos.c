#include <stdint.h>
#include "bm.h"
int score(const int8_t *x){int32_t tot=0;for(int j=0;j<D;j++){int b=0;while(b<BINSC-1&&hedge[j][b+1]<=x[j])b++;tot+=htab[j][b];}
int u=0;for(int i=0;i<NB-1;i++)if(hth[0][i]<=tot)u++;return u;}