package neuralnetwork.model;

import java.util.Arrays;

public final class NormalizationDecorator extends LayerDecorator {
    public NormalizationDecorator(Layer wrapped) {
        super(wrapped);
    }

    @Override
    public double[] compute(double[] input, boolean training) {
        double[] output = super.compute(input, training).clone();
        Values.vector(output, "layer output");
        double scale = Arrays.stream(output).map(Math::abs).max().orElseThrow();
        if (scale == 0.0) {
            return output;
        }
        double norm = 0.0;
        for (double value : output) {
            norm = Math.hypot(norm, value / scale);
        }
        for (int i = 0; i < output.length; i++) {
            output[i] = (output[i] / scale) / norm;
        }
        return output;
    }
}
