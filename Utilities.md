Contents
* [get_all_embedded_networks()](https://github.com/rfratila/aifred/wiki/Utilities#get_all_embedded_networks)
* [round_list()](https://github.com/rfratila/aifred/wiki/Utilities#round_list)
* [get_confusion_matrix()](https://github.com/rfratila/aifred/wiki/Utilities#get_confusion_matrix)
* [get_one_hot()](https://github.com/rfratila/aifred/wiki/Utilities#get_one_hot)
* [get_class()](https://github.com/rfratila/aifred/wiki/Utilities#get_class)
* [display_record()](https://github.com/rfratila/aifred/wiki/Utilities#display_record)
* [get_timestamp()](https://github.com/rfratila/aifred/wiki/Utilities#get_timestamp)

To use any of these:

`
from src.utils import *
`

# get_all_embedded_networks()
***
"""
    Return all embedded networks of type Network.

    Args:
        network: tallest point, hierarchically, of which to begin
            gathering the embedded networks

    Returns: a list of Networks in order of their stack
        example: if we have a model a[b[c]], it will return
        [a,b,c]. the specific layer that was attached can be extracted
        from the individual network itself.
    """

# round_list()
***
Return the same list with each item rounded off.

    Args:
        raw_list: float list
        decimals: how many decimal points to round to

    Returns: the rounded list

# get_confusion_matrix()
***
Calculate the confusion matrix for classification network predictions.

    Args:
        predicted: the class matrix predicted by the network.
                   Does not take one hot vectors.
        actual: the class matrix of the ground truth
                Does not take one hot vectors.

    Returns: the confusion matrix as numpy array (2D)

# get_one_hot()
***
Reformat truth matrix to same size as the output of the dense network.

    Args:
        in_matrix: the categorized 1D matrix

    Returns: a one-hot matrix representing the categorized matrix

# get_class()
***
Reformat truth matrix to be the classes in a 1D array.

    Args:
        in_matrix: one-hot matrix

    Returns: Class array


# display_record()
***
Display the training curve for a network training session.

    Args:
        record: the record dictionary for dynamic graphs during training, set to None if loading from file
        load_path: the saved record .pickle file to load

# get_timestamp()
***
Returns a 14 digit timestamp that is used for all saving to know which files are paired up with eachother