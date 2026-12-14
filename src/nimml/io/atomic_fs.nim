## Publication atomique de checkpoints (staging + fsync + rename).
## Sur Linux/POSIX : `rename(2)` est atomique dans le même système de fichiers.
import std/[os, strutils, times]
from posix import open, close, fsync, O_RDONLY

type
  ## Point d'injection de panne pour tests hostiles (nil = désactivé).
  AtomicFailHook* = proc(step: string) {.closure.}

var gAtomicFailHook*: AtomicFailHook

proc maybeFail*(step: string) =
  if gAtomicFailHook != nil:
    gAtomicFailHook(step)

proc uniqueSuffix(): string =
  let t = getTime()
  $t.toUnix & "-" & $t.nanosecond & "-" & $getThreadId()

proc fsyncPath*(path: string) =
  ## fsync du fichier (persistance des données).
  var f: File
  if not open(f, path, fmReadWriteExisting):
    if not open(f, path, fmAppend):
      raise newException(IOError, "fsyncPath: open " & path)
  try:
    let fd = cint(f.getOsFileHandle())
    if fsync(fd) != 0:
      raise newException(IOError, "fsync failed for " & path)
  finally:
    close(f)

proc fsyncDir*(dir: string) =
  ## fsync du répertoire (persistance des entrées dirent).
  let fd = open(dir.cstring, O_RDONLY)
  if fd < 0:
    raise newException(IOError, "fsyncDir: open " & dir)
  try:
    if fsync(fd) != 0:
      raise newException(IOError, "fsyncDir failed for " & dir)
  finally:
    discard close(fd)

proc writeFileAtomic*(path, content: string) =
  ## Écrit `content` via fichier temporaire + fsync + rename.
  let parent = parentDir(path)
  if parent.len > 0: createDir(parent)
  let tmp = path & ".tmp-" & uniqueSuffix()
  writeFile(tmp, content)
  maybeFail("writeFileAtomic.afterWrite")
  fsyncPath(tmp)
  maybeFail("writeFileAtomic.afterFsync")
  moveFile(tmp, path)
  maybeFail("writeFileAtomic.afterRename")
  if parent.len > 0:
    try: fsyncDir(parent)
    except CatchableError: discard

proc stagingDirName*(finalDir: string): string =
  finalDir & ".staging-" & uniqueSuffix()

proc publishDirectoryAtomic*(staging, finalDir: string) =
  ## Publie un répertoire staging vers `finalDir` de façon récupérable.
  ## Séquence : final → final.old (si existe) ; staging → final ; supprimer .old.
  ## Crash entre les renames : si `final` manque et `final.old` existe, le load
  ## doit préférer `.old` (voir `resolveCheckpointDir`).
  maybeFail("publish.before")
  let parent = parentDir(finalDir)
  if parent.len > 0: createDir(parent)
  fsyncDir(staging)
  maybeFail("publish.afterStagingFsync")
  let oldDir = finalDir & ".old"
  if dirExists(oldDir):
    removeDir(oldDir)
  if dirExists(finalDir):
    moveDir(finalDir, oldDir)
    maybeFail("publish.afterMoveAside")
  moveDir(staging, finalDir)
  maybeFail("publish.afterPublish")
  if parent.len > 0:
    try: fsyncDir(parent)
    except CatchableError: discard
  if dirExists(oldDir):
    try: removeDir(oldDir)
    except CatchableError: discard

proc resolveCheckpointDir*(path: string): string =
  ## Résout un chemin de checkpoint (dir, dir.old si recovery, ou legacy file stem).
  if dirExists(path): return path
  let old = path & ".old"
  if dirExists(old): return old
  if fileExists(path): return path ## legacy single-file weights
  if fileExists(path & ".train.json") or fileExists(path & ".meta.json"):
    return path ## legacy multi-file stem
  raise newException(IOError, "checkpoint introuvable: " & path)

proc checkpointDirFor*(path: string): string =
  ## Chemin de publication v2 à partir d'un stem API (`…/resume.safetensors` → `…/resume.nimmlckpt`).
  if path.endsWith(".nimmlckpt") or path.endsWith(".ckpt"):
    return path
  if path.endsWith(".safetensors"):
    return path[0 ..< path.len - ".safetensors".len] & ".nimmlckpt"
  path & ".nimmlckpt"
