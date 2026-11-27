package neuralnetwork.model;

import java.util.Random;

public final class DropoutDecorator extends LayerDecorator {
    private final double rate;
    private final Random random = new Random(42);

    public DropoutDecorator(Layer wrapped, double rate) {
        super(wrapped);
        Values.finite(rate, "dropout rate");
        if (rate < 0.0 || rate >= 1.0) {
            throw new IllegalArgumentException("Dropout rate must be between 0 (inclusive) and 1");
        }
        this.rate = rate;
    }

    @Override
    public double[] compute(double[] input, boolean training) {
        double[] output = super.compute(input, training).clone();
        if (training) {
            for (int i = 0; i < output.length; i++) {
                output[i] = random.nextDouble() < rate ? 0.0 : output[i] / (1.0 - rate);
                Values.finite(output[i], "dropout output");
            }
        }
        return output;
    }
}
