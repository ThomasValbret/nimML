## Compatibility facade for the former monolithic NN layer module.
import ../nn/layer
import ../nn/layers/[initialization,linear,activation,flatten,dropout,normalization,
                     convolution,pooling,batch_norm,embedding]
export layer,initialization,linear,activation,flatten,dropout,normalization,
       convolution,pooling,batch_norm,embedding
