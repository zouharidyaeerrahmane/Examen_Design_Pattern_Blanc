package neuralnetwork.model;

import java.util.ArrayList;
import java.util.List;
import java.util.Objects;
import java.util.function.UnaryOperator;

public final class NeuralNetworkBuilder {
    private final List<Layer> layers = new ArrayList<>();
    private double weight = 0.4;
    private double bias = 0.1;
    private boolean built;

    public NeuralNetworkBuilder weight(double weight) {
        ensureNotBuilt();
        Values.finite(weight, "weight");
        if (weight < 0.0 || weight > 1.0) {
            throw new IllegalArgumentException("Weight must be between 0 and 1");
        }
        this.weight = weight;
        return this;
    }

    public NeuralNetworkBuilder bias(double bias) {
        ensureNotBuilt();
        Values.finite(bias, "bias");
        this.bias = bias;
        return this;
    }

    public NeuralNetworkBuilder inputLayer(int size) {
        return add(new InputLayer(), size, ActivationFactory.create(ActivationType.IDENTITY));
    }

    public NeuralNetworkBuilder hiddenLayer(int size, ActivationFunction activation) {
        return add(new HiddenLayer(), size, activation);
    }

    public NeuralNetworkBuilder outputLayer(int size, ActivationFunction activation) {
        return add(new OutputLayer(), size, activation);
    }

    public NeuralNetworkBuilder decorateLastLayer(UnaryOperator<Layer> decoration) {
        ensureNotBuilt();
        if (layers.isEmpty()) {
            throw new IllegalStateException("Create a layer before decorating it");
        }
        layers.set(layers.size() - 1, Objects.requireNonNull(
                Objects.requireNonNull(decoration, "decoration").apply(layers.getLast()), "decorated layer"));
        return this;
    }

    public NeuralNetwork build() {
        ensureNotBuilt();
        if (layers.size() < 2) {
            throw new IllegalStateException("Create at least Input and Output layers");
        }
        built = true;
        NeuralNetwork network = new NeuralNetwork();
        for (int i = 0; i < layers.size(); i++) {
            if (i > 0) {
                for (Neuron source : layers.get(i - 1).getNeurons()) {
                    for (Neuron destination : layers.get(i).getNeurons()) {
                        source.connectTo(destination, weight);
                    }
                }
            }
            network.addLayer(layers.get(i));
        }
        return network;
    }

    private NeuralNetworkBuilder add(BaseLayer layer, int size, ActivationFunction activation) {
        ensureNotBuilt();
        Objects.requireNonNull(activation, "activation");
        if (size < 1) {
            throw new IllegalArgumentException("Layer size must be positive");
        }
        for (int i = 0; i < size; i++) {
            layer.addNeuron(new Neuron(i, layer instanceof InputLayer ? 0.0 : bias, activation));
        }
        layers.add(layer);
        return this;
    }

    private void ensureNotBuilt() {
        if (built) {
            throw new IllegalStateException("A builder can build only one network");
        }
    }
}
