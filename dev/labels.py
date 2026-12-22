"""Which drawings the network learns, and how they are split."""
CLASSES = ["apple", "bicycle", "cat", "eyeglasses", "fish", "flower",
           "house", "ice cream", "smiley face", "star", "tree", "umbrella"]
# A 13th answer, "something else", is trained on a mix of other things.
OTHER = ["squiggle", "zigzag", "line", "circle", "square", "triangle", "hand", "camouflage",
         "car", "book", "guitar", "snake", "cloud", "bird", "chair", "pants"]
# Never trained on at all: used only to test "I'm not sure" and teaching.
UNSEEN = ["moon", "hurricane", "scissors", "sailboat", "key", "lightning"]
TEST, TRAIN = 1000, 8000           # rows per class; the first rows are held out
OTHER_TEST, OTHER_TRAIN = 100, 800  # rows per "something else" category
