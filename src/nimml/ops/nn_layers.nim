## Façade de compatibilité (N4) : réexporte les couches NN découpées.
## Garder batch_norm / embedding alignés avec `nn/layers/*` à chaque ajout.
import ../nn/layer
import ../nn/layers/[initialization,linear,activation,flatten,dropout,normalization,
                     convolution,pooling,batch_norm,embedding,recurrent,dense_fused,
                     fusions,softmax_layer,shape_ops]
export layer,initialization,linear,activation,flatten,dropout,normalization,
       convolution,pooling,batch_norm,embedding,recurrent,dense_fused,fusions,
       softmax_layer,shape_ops
