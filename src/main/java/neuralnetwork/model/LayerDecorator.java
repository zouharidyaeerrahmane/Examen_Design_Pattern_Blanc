package neuralnetwork.model;

import java.util.List;
import java.util.Objects;

public abstract class LayerDecorator implements Layer {
    protected final Layer wrapped;

    protected LayerDecorator(Layer wrapped) {
        this.wrapped = Objects.requireNonNull(wrapped, "wrapped");
    }

    @Override
    public double[] compute(double[] input, boolean training) {
        return wrapped.compute(input, training);
    }

    @Override
    public List<Neuron> getNeurons() {
        return wrapped.getNeurons();
    }
}
