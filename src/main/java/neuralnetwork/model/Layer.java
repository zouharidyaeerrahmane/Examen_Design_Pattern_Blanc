package neuralnetwork.model;

import java.util.List;

public interface Layer {
    double[] compute(double[] input, boolean training);

    List<Neuron> getNeurons();
}
