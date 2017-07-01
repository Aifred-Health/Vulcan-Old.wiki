Contents
* round_list()
* get_confusion_matrix()
* get_one_hot()
* get_class()
* display_record()
* get_timestamp()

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
Display the training curve for a network training session.

    Args:
        record: the record dictionary for dynamic graphs during training, set to None if loading from file
        load_path: the saved record .pickle file to load

# get_timestamp()
***
Returns a 14 digit timestamp that is used for all saving to know which files are paired up with eachother