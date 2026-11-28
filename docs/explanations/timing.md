# `timing.py`: measuring speed fairly (experiment E5)

## What it does
`time_call(fn, warmup=5, runs=20)` runs a function 5 times without measuring, then 20 times with a
stopwatch, and returns the **median** time in milliseconds. E5 uses it for every enhancement method
(on 50 images) and for every model.

## Key idea and analogy
Timing one run is like timing one lap of a runner who has just woken up: the first lap is slow
(warm-up), and one lap can be spoiled by a stumble. So we let the runner warm up, time many laps,
and report the middle value (the median), which ignores the odd stumble.

## Walkthrough of the important lines

```python
for _ in range(warmup):
    fn()
```
The first calls are slower: memory is allocated, caches fill, a GPU starts up. They are not timed.

```python
t0 = time.perf_counter()
fn()
if sync is not None:
    sync()
```
`perf_counter` is Python's most precise clock. On a GPU, work runs in the background, so
`torch.cuda.synchronize` (passed as `sync`) waits until the GPU has really finished before the clock
is read. Without it, GPU times would look impossibly small.

```python
float(np.median(arr))
```
The median is the middle value. One slow run (for example when Windows updates something in the
background) changes the mean a lot but the median hardly at all.

## Viva questions
1. **Why the median and not the mean?** It is not pulled up by a few unusually slow runs.
2. **Why warm-up runs?** The first runs include one-off start-up costs that a real system pays only once.
3. **Why synchronise the GPU?** GPU calls return before the work is done; without waiting, we would
   measure only the time to *start* the work.
4. **What does "real-time" mean here?** A camera gives about 30 frames per second, so about 33 ms per
   frame. Classical enhancement takes a few milliseconds, much less than the segmentation itself.
