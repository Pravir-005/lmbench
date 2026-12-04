# Records docs/demo.gif with VHS (https://github.com/charmbracelet/vhs).
#   Arch:    sudo pacman -S vhs        (also needs ttyd and ffmpeg)
#   Run:     vhs docs/demo.tape
# Before recording, create results.json with a real full run:  lmbench run -o results.json
# Tune the Sleep values so each output is fully visible before the next command.
Output docs/demo.gif

Set Shell "bash"
Set FontSize 16
Set Width 1200
Set Height 720
Set Padding 20
Set TypingSpeed 45ms

Type "lmbench hardware"
Enter
Sleep 3s

Type "lmbench models"
Enter
Sleep 3s

Type "lmbench speed -m qwen2.5:7b --runs 1"
Enter
Sleep 30s

Type "clear"
Enter
Type "lmbench report three_models.json"
Enter
Sleep 6s

Type "lmbench recommend three_models.json -p coding --max-vram 4"
Enter
Sleep 6s
