# Contents
* [Stitching networks together](https://github.com/rfratila/Vulcan/wiki/Advanced-features#stitching-networks-together)
* [Custom cost function](https://github.com/rfratila/Vulcan/wiki/Advanced-features#custom-cost-function)
* [Snapshot ensemble](https://github.com/rfratila/Vulcan/wiki/Advanced-features#snapshot-ensemble)

# Stitching networks together
***

When creating another network but you want the input to be that of another network, you have to specify the `input_network` parameter. You can pass  an entire network with:

```
input_var = T.fmatrix('input')
y = T.fmatrix('truth')

network_auto_config = {
    'mode': 'dense',
    'units': [784, 392, 784],
    'dropouts': [0.2, 0.2, 0.2],
}

autoencoder = Network(
    name='autoencoder_mnist',
    dimensions=(None, int(train_images.shape[1])),
    input_var=input_var,
    y=y,
    config=network_auto_config,
    input_network=None,
    num_classes=None
)

autoencoder.save_model() # not required 

network_dense_config = {
    'mode': 'dense',
    'units': [1024, 1024, 784],
    'dropouts': [0.2, 0.2, 0.2],
}

dense_net = Network(
    name='3_dense',
    dimensions=(None, int(train_images.shape[1])),
    input_var=input_var,
    y=y,
    config=network_dense_config,
    input_network={'network': autoencoder, 'layer': 4, 'get_params': False},
    num_classes=10
)
dense_net.save_model() # can also save the input_network
```
You just need to specify:
* network: a Network object
* layer: the index of the layer to get output from. NOTE: 0 indexed; input layer and noise/pool layers are 
         included in the list of layers for a network.
* get_params: if you want the input model to be trainable by the receiving network

You can load up embedded networks just by loading the deepest network just as you normally would [load](https://github.com/rfratila/Vulcan/wiki/How-to-Use#loading-a-network-from-disk) a network. Behind the scenes, it will extract the other networks and recursively build the Theano graph. You can use the [get_all_embedded_networks()](https://github.com/rfratila/Vulcan/wiki/Utilities#get_all_embedded_networks()) from utils to get a list of the embedded networks in ascending order. Shallower networks will be saved automatically if not already saved before the deeper network. ***NOTE*** If you choose to train a shallower network some more, make sure to save it and then save the deepest network again to update it.

# Custom cost function
***
Once you have specified a new cost function, you need to update the necessary properties of the network using:
```
my_net.cost = new_cost
my_net.trainer = my_net.create_trainer()
my_net.val_cost = new_cost
my_net.validator = my_net.create_validator()
```
# Snapshot ensemble
***
With snapshot learning you specify a network just like you would normally.
```
input_var = T.fmatrix('input')
y = T.fmatrix('truth')

network_dense_config = {
    'mode': 'dense',
    'units': [256],
    'dropouts': [0.5],
}

dense_net = Network(
    name='3_dense',
    dimensions=(None, int(train_images.shape[1])),
    input_var=input_var,
    y=y,
    config=network_dense_config,
    input_network=None,
    num_classes=10,
    activation='selu',
    pred_activation='softmax',
    optimizer='adam',
    learning_rate=0.01
)
```

Then you can create a snapshot module where you feed it the network you designed.
```
from vulcanai.snapshot_ensemble import Snapshot

ensemble_dense = Snapshot(
    name='snap_test',
    template_network=dense_net,
    n_snapshots=2
)

ensemble_dense.train(
    epochs=2,
    train_x=train_images[:50000],
    train_y=train_labels[:50000],
    val_x=train_images[50000:60000],
    val_y=train_labels[50000:60000],
    batch_ratio=0.05,
    plot=True
)

run_test(ensemble_dense, test_x=train_images[50000:60000], test_y=train_labels[50000:60000])
ensemble_dense.save_model()
```
