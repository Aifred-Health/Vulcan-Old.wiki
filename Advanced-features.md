# Contents
* [Stitching networks together](https://github.com/rfratila/aifred/wiki/How-to-Use#stitching-networks-together)
* [Custom cost function](https://github.com/rfratila/aifred/wiki/How-to-Use#custom-cost-function)

# Stitching networks together
***

When creating another network but you want the input to be that of another network, you have to specify the `input_network` parameter. You can either pass  an entire network with:

```
input_var = another_network.input_var,
y = another_network.y,
input_network=another_network.network
```

or a specific layer from a network with:

```
input_var = another_network.input_var,
y = another_network.y,
input_network=another_network.layers[2]
```

# Custom cost function
***
Once you have specified a new cost function, you need to update the neccesary properties of the network using:
```
my_net.cost = new_cost
my_net.trainer = my_net.create_trainer()
```