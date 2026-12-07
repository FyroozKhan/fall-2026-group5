# Project video (`demo/fig/`)

A one-minute video that sums up the whole project. It is the quickest way to see what the
project does without reading the paper or running the code.

## Files

| File | What it is |
|---|---|
| `video.mp4` | The full one-minute project video (MP4). Download it or open it on GitHub to play it. |
| `demo.gif` | A silent, 2x fast-forward version of the video (about 30 seconds) as an animated GIF. GitHub plays GIFs directly inside a README, so this is the version shown at the top of the [root README](../../README.md). Click it to open the full video with sound. |
| `README.md` | This file. |

## What the video covers

1. **The question:** a CNN can be very accurate and still make mistakes in a systematic way.
   Where in its feature space do the mistakes and the unfamiliar inputs gather?
2. **The method:** train a LeNet-5 CNN, take its 84-dimensional features and fit a
   self-organizing map (SOM) on them with the NNSOM library.
3. **The three uses of the map:** error analysis (hotspot cells), novelty detection and
   guided retraining, on MNIST and Fashion-MNIST.
4. **The main results:** what the map does well and where simpler baselines do better.

## How the video is shown in the root README

The root README shows the GIF, and clicking it opens the MP4:

```markdown
[![demo.gif](demo/fig/demo.gif)](demo/fig/video.mp4)
```

## Notes

- The GIF is made from the MP4 with ffmpeg. `setpts=PTS/2` plays it at twice the speed:

  ```bash
  ffmpeg -i video.mp4 -an -vf "setpts=PTS/2,fps=10,scale=1080:-1:flags=lanczos,split[a][b];[a]palettegen=max_colors=256:stats_mode=diff[p];[b][p]paletteuse=dither=sierra2_4a:diff_mode=rectangle" -loop 0 demo.gif
  ```

- These files are a demo, not a results figure, so they are MP4 and GIF instead of PDF.
- Both files are kept small (a few MB each) and are stored in git, not DVC, so that GitHub
  can show them on the repository page.
