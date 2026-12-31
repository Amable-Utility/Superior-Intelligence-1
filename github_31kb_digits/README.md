# A 29.7 KB digit reader: team clusters on MNIST

A handwritten-digit model that fits in **29,723 bytes** and reads **95.27%** of the 10,000 MNIST test digits correctly.
It is trained without backpropagation: neurons are kept, copied or replaced depending on how much they help their
cluster.

| Model | File size | Right on the MNIST test |
|---|---|---|
| Standard model (softmax regression, 7,850 weights at 4 bytes) | 31,400 bytes | 92.25% |
| **Team clusters (this repository)** | **29,723 bytes** | **95.27%** |

The two files are the same size, but this model stores 1 byte per number and the standard model 4. So it holds about
29,600 numbers against 7,850.

## How it works

- **15 clusters of 25 neurons** (375 neurons). Each cluster watches one 15x15 area of the 28x28 image.
- **Each neuron** sees a 3x3 patch inside that area. It multiplies the 9 pixels by its own 9 values and reports one
  number: how strongly it sees its pattern.
- **Each cluster** reads its 25 reports together and compares them with combinations it remembers: **7 memories per
  digit**. The closer the match, the more it believes in that digit. The 15 clusters add up their beliefs, and the
  digit with the most wins.
- **Learning, without gradients:**
  - A cluster finds its least helpful neuron and tries a slightly changed copy of its most helpful one in its place.
    The copy stays only if the cluster gets better.
  - When a cluster gets an image right, the image is blended into the closest memory. When it gets one wrong, the
    right digit's closest memory is pulled towards the image, and the wrong match is pushed away.
- **Competition for places:** 196 clusters start, one on every possible spot. After one pass, the ones whose loss the
  group misses least are removed one at a time, until 15 are left. These 15 train on.
- **Packing:** neuron values and remembered reports are rounded to 1 byte each.

## Running it

Needs Python with NumPy. CuPy (with an NVIDIA GPU) is used if it is installed, otherwise everything runs on the CPU.

1. Put the MNIST dataset in a folder called `mnist` next to the scripts: either `mnist.zip`, or its four files
   (`train-images-idx3-ubyte`, `train-labels-idx1-ubyte`, `t10k-images-idx3-ubyte`, `t10k-labels-idx1-ubyte`, packed
   as `.gz` or not). MNIST is not included here.
2. Test the saved model:

   ```
   python small.py --size 31 --test
   ```

3. Or train it again from the start (this writes over `brain/digits_31kb.bin`):

   ```
   python small.py --size 31
   ```

`small.py` also has `--size 8` (an 8 KB model) and the default 0.25 MB model.

## Files

| File | What it is |
|---|---|
| `small.py` | The small models: training, the competition for places, packing into one file, and testing the file |
| `teams.py` | Team clusters: neurons, memories and how they learn |
| `digits.py` | Reading MNIST, the GPU/CPU switch, and the earlier single-neuron versions the team clusters grew from |
| `brain/digits_31kb.bin` | The trained 29,723-byte model |

Tested with NumPy 2.6.0 and CuPy 14.3.0.
