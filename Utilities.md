Contents
* [display_tsne()](https://github.com/rfratila/Vulcan/wiki/Utilities#display_tsne)
* [display_receptive_fields()](https://github.com/rfratila/Vulcan/wiki/Utilities#display_receptive_fields)
* [get_notable_indices()](https://github.com/rfratila/Vulcan/wiki/Utilities#get_notable_indices)
* [display_saliency_overlay()](https://github.com/rfratila/Vulcan/wiki/Utilities#display_saliency_overlay)
* [get_saliency_map()](https://github.com/rfratila/Vulcan/wiki/Utilities#get_saliency_map)
* [get_all_embedded_networks()](https://github.com/rfratila/Vulcan/wiki/Utilities#get_all_embedded_networks)
* [round_list()](https://github.com/rfratila/Vulcan/wiki/Utilities#round_list)
* [get_confusion_matrix()](https://github.com/rfratila/Vulcan/wiki/Utilities#get_confusion_matrix)
* [get_one_hot()](https://github.com/rfratila/Vulcan/wiki/Utilities#get_one_hot)
* [get_class()](https://github.com/rfratila/Vulcan/wiki/Utilities#get_class)
* [display_record()](https://github.com/rfratila/Vulcan/wiki/Utilities#display_record)
* [get_timestamp()](https://github.com/rfratila/Vulcan/wiki/Utilities#get_timestamp)
* [stitch_datasets()](https://github.com/rfratila/Vulcan/wiki/Utilities#stitch_datasets)

To use any of these:

`
from vulcanai.utils import *
`
# display_tsne()
***
    t-distributed Stochastic Neighbor Embedding (t-SNE) visualization [1].

    [1]: Maaten, L., Hinton, G. (2008). Visualizing Data using t-SNE.
            JMLR 9(Nov):2579--2605.

    Args:
        train_x: 2d numpy array (batch, features) of samples
        train_y: 2d numpy array (batch, labels) for samples
        label_map: a dict of labelled (int, string) key, value pairs

# display_receptive_fields()
***
    Display receptive fields of layers from a network [1].

    [1]: Luo, W., Li, Y., Urtason, R., Zemel, R. (2016).
         Understanding the Effective Receptive Field in Deep
         Convolutional Neural Networks. Advances in Neural Information
         Processing Systems, 29 (NIPS 2016)


    Args:
        network: Network object
        layer: list of layer indices to get fields from
        top_k: most and least k important features from field

    Returns a dict of the top k and bottom k important features.

# get_notable_indices()
***
    Return dict of top k and bottom k features useful from matrix.

    Args:
        matrix: 1d numpy array
        top_k: defaults to top and bottom 5 indices

# display_saliency_overlay()
***
    Plots overlay saliency map over image.

    Args:
        image: numpy array (1d vector) for single image
        saliency_map: numpy array (1d vector) for image
        shape: the dimensions of the image. defaults to mnist.

# get_saliency_map()
***
    Calculate the saliency map for all input samples.

    Calculates the derivative of the score w.r.t the input.
    Helps with getting the 'why' from a prediction.

    Args:
        network: Network type to get saliency from
        input_data: ndarray(2D), batch of samples

    Returns saliency map for all given samples

# get_all_embedded_networks()
***
    Return all embedded networks of type Network.

    Args:
        network: tallest point, hierarchically, of which to begin
            gathering the embedded networks

    Returns: a list of Networks in order of their stack
        example: if we have a model a->b->c, it will return
        [c,b,a]. the specific layer that was attached can be extracted
        from the individual network itself.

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
Returns a 14 digit timestamp that is used for all saving to know which files are paired up with each other

# stitch_datasets()
***
Concatenate 2 or more datasets together specifying a list of features which require an extra present column. If no list of features is specified, add present column for all features.

    Args:
        df_list: list of dataframes to stitch together
        on: key that specifies which features column to use in each dataset to identify the specific examples of all datasets
        index_list: list of feature columns to add present bit (default None)

    Returns: concatenated dataframe
