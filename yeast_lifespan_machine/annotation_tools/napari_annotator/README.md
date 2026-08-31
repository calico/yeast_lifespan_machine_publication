# Annotation tool
![Napari Annotator](napari_screen_shot.png)
## Installation and running
1. Download `run_annotator.command`
2. Make executable `chmod a+x run_annotator.command`
3. Double-click it (Right click "Open" the first time)
4. You will be prompted for your sudo password to disable spotlight/ifind indexing of the mounted file share (but see issue below).

## If shutdown fails

Sometimes, you will see this error:

```
Unmount failed for /Users/adamw/Applications/yeast_lifespan_machine/annotation_tools/napari_annotator/.data/mounted_share
Error: Command 'diskutil unmount /Users/adamw/Applications/yeast_lifespan_machine/annotation_tools/napari_annotator/.data/mounted_share' returned non-zero exit status 1.
Couldn't unmount, will try 49 more times.
```
It will continue counting down until the program crashes.

This is due to spotlight/ifind indexing the mounted file system _despite_ our explicit instructions not to do so. This has something to do with recent versions of the OS that we have no control over.

### Workaround

The easiest way to fix this is to open Activity Monitor, locate the `ifind` process, and hit the "Stop" button (octogon with 'x' in it).

If you catch it in time, the program should exit cleanly.

## Annotating LifespanAnnotation_v1

Ask Nate if you are interested in doing another type of annotation. 

  1. Select an experiment from the dropdown menu.
  2. Once >1 movie is ready, click "Load Movie".
  3. Scroll forward to assess quality (is there a cell that can be annotated with reasonable confidence).
      - ProTip: Press '<' (Shift+,) to jump back to the start of the movie.
  4. Skip annotation if quality is low (Load next movie button).
  5. If good quality, annotate budding events (b) until cell dies (x), washes out (w), or washes out when looks like it is death is imminent (y).
  6. On the same frame as you hit "x", "w" or "y", highlight if you don't feel confident about your annotation (number keys 1 to 9 with increasing quality).
      6.a If a dramatic change in quality happened during the movie, highlight that on the frame it happens (using 1 to 9)
  Button definitions:
      * b -- to mark frame of cell division
      * d -- to mark frame of cell death
      * y -- convinced cell is dead, but no lysis observed
      * w -- to mark frame of mother cell washout
      * n -- to mark frame of start of lifespan (likely after a washout)
      * ⌘z -- to remove annotation from frame
      * N (shift + n) -- to save annotations and move to next catcher
      * R (shift + r) -- to reset annotations for this catcher
      left or right -- to change frame of movie
