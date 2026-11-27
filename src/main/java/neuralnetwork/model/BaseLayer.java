package neuralnetwork.model;

import java.util.ArrayList;
import java.util.Collections;
import java.util.List;
import java.util.Objects;

public abstract class BaseLayer implements Layer {
    protected final List<Neuron> neurons = new ArrayList<>();

    public void addNeuron(Neuron neuron) {
        Objects.requireNonNull(neuron, "neuron");
        if (neuron.getIndex() != neurons.size()) {
            throw new IllegalArgumentException("Neuron indices must be consecutive from zero");
        }
        neurons.add(neuron);
    }

    @Override
    public List<Neuron> getNeurons() {
        return Collections.unmodifiableList(neurons);
    }

    @Override
    public double[] compute(double[] input, boolean training) {
        return applyActivations(computeLogits(input));
    }

    protected double[] computeLogits(double[] input) {
        Values.vector(input, "input");
        if (neurons.isEmpty()) {
            throw new IllegalStateException("A layer must contain neurons");
        }
        double[] z = new double[neurons.size()];
        for (Neuron neuron : neurons) {
            z[neuron.getIndex()] = neuron.weightedSum(input);
        }
        return z;
    }

    protected double[] applyActivations(double[] z) {
        double[] output = new double[neurons.size()];
        for (Neuron neuron : neurons) {
            output[neuron.getIndex()] = neuron.activate(z);
        }
        return output;
    }
}
