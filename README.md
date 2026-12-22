# Inkling

Draw a doodle and a small neural network guesses what it is while you draw. It then highlights the lines that convinced it.

[![Inkling trailer: a doodle looks like an apple until it grows ears, then the lines that made it a cat light up](docs/trailer-preview.webp)](https://suryasreenivasan.github.io/#trailer-inkling)

[▶ Watch the trailer with sound](https://suryasreenivasan.github.io/#trailer-inkling)

**[Try it in your browser](https://suryasreenivasan.github.io/inkling/)**

The network is written from scratch: numpy for training, plain JavaScript in the page, no machine learning libraries. To run your own copy, open `index.html`. There is nothing to install.

It knows apple, bicycle, cat, eyeglasses, fish, flower, house, ice cream, smiley face, star, tree and umbrella. You can teach it up to three more.

![Someone's cat, bicycle and umbrella being drawn while the guesses change](docs/inkling.gif)

## How well it works

Measured on 13,600 drawings from [Quick, Draw!](https://github.com/googlecreativelab/quickdraw-dataset) that were kept out of training:

| Question | Result |
| --- | --- |
| Picks the right one of 13 answers (the 12 things or "something else") | 91.8% |
| Right when it is sure enough to answer | 97.8% |
| How often it is sure enough, for the 12 things it knows | 91.8% |
| Says "I'm not sure" for the kinds of other drawings it trained on | 93.9% |
| Says "I'm not sure" for six kinds of drawing it never trained on | 74.4% |

So about a quarter of the time, a drawing of something it has never met gets a confident wrong answer. Its weakest categories are eyeglasses (87.5%) and cat (90.4%). The full table of mix-ups is at the bottom of the page.

I looked at the held-out score after each training pass, but did not use it to change the design or pick a stopping point.

**Teaching** is a harder test. From five drawings of something new, it recognised 62 of 90 others (69%): sailboat 27 of 30, lightning 21 of 30 and key 14 of 30. Accuracy on the original things went from 92.9% to 92.6%. Those drawings came from many different people, so your own should be easier.

## How it works

If you know loops and 2D arrays, you can follow all of it.

1. **Shrink.** Your drawing becomes a 28 × 28 array of numbers, from 0 (blank) to 1 (ink).
2. **Filters.** A filter is a 5 × 5 array of weights. It slides over the picture, and at each spot you multiply the 25 pairs of numbers and add them up. A big total means that patch looks like the filter. Twelve filters give twelve new pictures.
3. **Filters again.** After keeping the largest number in each 2 × 2 block, 24 more filters look for combinations of what the first ones found.
4. **Score.** The results are combined into 64 numbers, and those into one score per answer. The scores are then turned into percentages that add up to 100.

Nobody chose the 42,237 weights. Training starts with random ones, shows the network a drawing, and works out for every weight whether nudging it up or down would have made the answer less wrong. That is backpropagation. Repeat for 108,800 drawings, five times over, and it takes about five minutes on two CPU cores.

**Which lines mattered?** The page rubs out one short piece of your drawing at a time and asks the network again. If its confidence drops, that piece gets highlighted.

**How does teaching work?** The 64 numbers already describe drawings well, so a new category only needs one new set of 64 weights. The page trains those on your drawings, plus stored examples of the old categories so the new one doesn't take over. Everything stays in your browser's storage.

## The part that usually goes wrong

Doodle demos often score well in testing and badly on the page, because the page shrinks drawings differently from the training data. Here `ink.js` repeats the dataset's steps: centre the drawing, scale it, simplify the lines, and use the same pen width.

To check, I redrew 1,800 held-out doodles from their pen strokes with this method. The network got 92.7% of them right, against 92.9% on Google's own pictures of the same doodles.

## Checks

| Run | What it checks |
| --- | --- |
| `python dev/test_gradients.py` | Backpropagation agrees with nudging weights and measuring |
| `python dev/test_accuracy.py` | The saved weights reproduce the accuracy on 2,600 held-out drawings |
| Open `dev/test.html` | JavaScript matches numpy, and the teaching results above |

To train it again: `python dev/fetch_data.py` (about 100 MB), `python dev/train.py 5`, then `python dev/export.py`.

## Credits

The drawings come from Google's Quick, Draw! dataset, used under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). That covers `examples.js`, `dev/fixtures.js` and `dev/heldout.npz`. The code is under the [MIT License](LICENSE).
