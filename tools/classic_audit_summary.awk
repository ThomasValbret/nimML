# POSIX awk: per-configuration medians of explicit benchmark measurements.
# Do not convert uint64 hashes to floating point.
function median(k,field,n,   i,j,v,a) {
  for(i=1;i<=n;i++) {
    v=values[k,field,i]+0
    j=i-1
    while(j>=1 && a[j]>v) {a[j+1]=a[j]; j--}
    a[j+1]=v
  }
  if(n%2) return a[(n+1)/2]
  return (a[n/2]+a[n/2+1])/2
}
BEGIN {
  FS=OFS=","
  print "case,rows,cols,nnz,layout,threads,samples,fit_median_ms,predict_median_ms,codec_median_ms,hash_consistent"
}
NR==1 {next}
NF==12 {
  k=$1 OFS $2 OFS $3 OFS $4 OFS $5 OFS $6
  if(!(k in count)) {order[++groups]=k; hashes[k]=$11 ":" $12; ok[k]=1}
  n=++count[k]
  for(f=8;f<=10;f++) values[k,f,n]=$f
  if(hashes[k]!=($11 ":" $12)) ok[k]=0
}
END {
  for(i=1;i<=groups;i++) {
    k=order[i]; n=count[k]
    printf "%s,%d,%.9g,%.9g,%.9g,%d\n",k,n,median(k,8,n),median(k,9,n),median(k,10,n),ok[k]
  }
}
