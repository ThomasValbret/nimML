## Cartographie de noms de checkpoints externes (style HuggingFace) → clés nimML.
## Permet de recharger des tenseurs sous noms étrangers avec parité des logits.
import std/tables
import ../core/[alloc, tensor]
import ../nn/layer
import ../nn/architectures/transformer/[models, blocks]
import ../nn/layers/sequence_common

type
  HfNameMap* = object
    ## Alias `nom_externe` → `nom_nimml` (état nommé du LanguageModel).
    aliases*: Table[string, string]

proc hfNameMap*(): HfNameMap =
  HfNameMap(aliases: initTable[string, string]())

proc addAlias*(m: var HfNameMap; externalName, nimmlName: string) =
  trCheck(externalName.len > 0 and nimmlName.len > 0, "alias vide")
  m.aliases[externalName] = nimmlName

proc putParamViews(dst: var Table[string, Tensor]; prefix: string; l: Layer) =
  ## Enregistre des **vues** live `prefix.weight` / `.bias` / `.p{i}`.
  if l.params.len == 1:
    dst[prefix & ".weight"] = l.params[0]
  elif l.params.len == 2:
    dst[prefix & ".weight"] = l.params[0]
    dst[prefix & ".bias"] = l.params[1]
  else:
    for i, p in l.params:
      dst[prefix & ".p" & $i] = p

proc languageModelNamedWeightViews*(m: LanguageModelLayer): Table[string, Tensor] =
  ## Vues live vers les tenseurs du LM (pour chargement in-place).
  ## Tête tied (`TiedLmHeadLayer`) : biais seul sous `model.lm_head.bias`
  ## (le poids est `model.embed.weight`, partagé — jamais exposé en double).
  result = initTable[string, Tensor]()
  let bb = m.backbone
  putParamViews(result, "model.embed", bb.embedding)
  putParamViews(result, "model.pos", bb.position)
  for bi, blk in bb.blocks:
    let p = "model.blocks." & $bi
    putParamViews(result, p & ".attn.q", blk.attn.qProj)
    putParamViews(result, p & ".attn.k", blk.attn.kProj)
    putParamViews(result, p & ".attn.v", blk.attn.vProj)
    putParamViews(result, p & ".attn.o", blk.attn.oProj)
    putParamViews(result, p & ".norm1", blk.norm1)
    putParamViews(result, p & ".norm2", blk.norm2)
    let ff = requireDenseFfn(blk)
    putParamViews(result, p & ".ff.up", ff.up)
    putParamViews(result, p & ".ff.down", ff.down)
    if ff.gate != nil:
      putParamViews(result, p & ".ff.gate", ff.gate)
  putParamViews(result, "model.norm", bb.norm)
  if m.tiedEmbeddings:
    trCheck(m.head of TiedLmHeadLayer and m.head.params.len == 1,
            "tied LM head attend un biais unique")
    result["model.lm_head.bias"] = m.head.params[0]
  else:
    putParamViews(result, "model.lm_head", m.head)

proc languageModelNamedWeights*(m: LanguageModelLayer): Table[string, Tensor] =
  ## État nommé stable (copies), distinct des clés plates `p0`… de `layerWeights`.
  result = initTable[string, Tensor]()
  for k, t in languageModelNamedWeightViews(m):
    result[k] = trCopy(t)

proc gpt2LikeNameMap*(depth: int): HfNameMap =
  ## Aliases GPT-2-like pour projections **séparées** Q/K/V (pas de c_attn fusionné).
  ## Pour un vrai checkpoint GPT-2 HF (`c_attn`), utiliser `io/gpt2.nim`.
  result = hfNameMap()
  result.addAlias("transformer.wte.weight", "model.embed.weight")
  result.addAlias("transformer.wpe.weight", "model.pos.weight")
  for i in 0..<depth:
    let h = "transformer.h." & $i
    let b = "model.blocks." & $i
    result.addAlias(h & ".ln_1.weight", b & ".norm1.weight")
    result.addAlias(h & ".ln_1.bias", b & ".norm1.bias")
    result.addAlias(h & ".ln_2.weight", b & ".norm2.weight")
    result.addAlias(h & ".ln_2.bias", b & ".norm2.bias")
    result.addAlias(h & ".attn.q_proj.weight", b & ".attn.q.weight")
    result.addAlias(h & ".attn.q_proj.bias", b & ".attn.q.bias")
    result.addAlias(h & ".attn.k_proj.weight", b & ".attn.k.weight")
    result.addAlias(h & ".attn.k_proj.bias", b & ".attn.k.bias")
    result.addAlias(h & ".attn.v_proj.weight", b & ".attn.v.weight")
    result.addAlias(h & ".attn.v_proj.bias", b & ".attn.v.bias")
    result.addAlias(h & ".attn.c_proj.weight", b & ".attn.o.weight")
    result.addAlias(h & ".attn.c_proj.bias", b & ".attn.o.bias")
    result.addAlias(h & ".mlp.c_fc.weight", b & ".ff.up.weight")
    result.addAlias(h & ".mlp.c_fc.bias", b & ".ff.up.bias")
    result.addAlias(h & ".mlp.c_proj.weight", b & ".ff.down.weight")
    result.addAlias(h & ".mlp.c_proj.bias", b & ".ff.down.bias")
  result.addAlias("transformer.ln_f.weight", "model.norm.weight")
  result.addAlias("transformer.ln_f.bias", "model.norm.bias")
  result.addAlias("lm_head.weight", "model.lm_head.weight")
  result.addAlias("lm_head.bias", "model.lm_head.bias")

proc applyHfNameMap*(external: Table[string, Tensor]; map: HfNameMap):
                    Table[string, Tensor] =
  ## Renomme les tenseurs externes ; les clés déjà nimML passent telles quelles
  ## si absentes de la table d'alias.
  result = initTable[string, Tensor]()
  for k, t in external:
    let dest = if map.aliases.hasKey(k): map.aliases[k] else: k
    trCheck(not result.hasKey(dest), "clé cible dupliquée: " & dest)
    result[dest] = t

proc restoreNamedInto*(dst: Table[string, Tensor]; src: Table[string, Tensor]) =
  ## Copie `src[k]` → `dst[k]` pour chaque clé de `dst` (formes vérifiées d'abord).
  for k, p in dst:
    trCheck(src.hasKey(k), "tenseur manquant: " & k)
    trCheck(src[k].shape == p.shape, "forme incompatible: " & k)
  for k, p in dst:
    p.copyInto(src[k])

proc loadLanguageModelNamed*(m: LanguageModelLayer; tensors: Table[string, Tensor]) =
  ## Charge un état nommé (éventuellement déjà remappé) dans le LM.
  m.weightsChanged()
  var live = languageModelNamedWeightViews(m)
  restoreNamedInto(live, tensors)

proc loadLanguageModelMapped*(m: LanguageModelLayer;
                              external: Table[string, Tensor];
                              map: HfNameMap) =
  ## Remap HF → nimML puis charge ; ignore les clés externes non mappées et
  ## absentes de l'état nommé.
  let remapped = applyHfNameMap(external, map)
  var filtered = initTable[string, Tensor]()
  let live = languageModelNamedWeightViews(m)
  for k, t in remapped:
    if live.hasKey(k):
      filtered[k] = t
  trCheck(filtered.len == live.len,
          "checkpoint incomplet après remap (" & $filtered.len & "/" &
          $live.len & ")")
  loadLanguageModelNamed(m, filtered)

proc exportLanguageModelHf*(m: LanguageModelLayer; map: HfNameMap):
                           Table[string, Tensor] =
  ## Exporte sous noms externes (inverse partielle des aliases).
  let named = languageModelNamedWeights(m)
  var inv = initTable[string, string]()
  for ext, nim in map.aliases:
    ## Premier alias gagne si plusieurs externes pointent vers la même clé.
    if not inv.hasKey(nim): inv[nim] = ext
  result = initTable[string, Tensor]()
  for k, t in named:
    let outName = if inv.hasKey(k): inv[k] else: k
    result[outName] = t
