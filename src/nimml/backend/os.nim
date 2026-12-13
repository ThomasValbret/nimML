## Façade OS : Linux / macOS / Windows.
when defined(linux):
  import ./os/linux
  export linux
elif defined(macosx):
  import ./os/macos
  export macos
elif defined(windows):
  import ./os/windows
  export windows
else:
  import ./os/common
  export common
