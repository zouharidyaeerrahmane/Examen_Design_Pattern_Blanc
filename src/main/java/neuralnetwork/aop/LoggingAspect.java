package neuralnetwork.aop;

import java.util.Set;
import java.util.logging.Level;
import java.util.logging.Logger;
import org.aspectj.lang.ProceedingJoinPoint;
import org.aspectj.lang.annotation.Around;
import org.aspectj.lang.annotation.Aspect;

@Aspect
public class LoggingAspect {
    private final Logger logger = Logger.getLogger(LoggingAspect.class.getName());
    private static final Set<String> MAIN_OPERATIONS = Set.of("addLayer", "train", "fit", "predict");

    @Around("execution(* neuralnetwork.model..*(..))")
    public Object log(ProceedingJoinPoint joinPoint) throws Throwable {
        String method = joinPoint.getSignature().toShortString();
        Level level = joinPoint.getSignature().getDeclaringTypeName().equals("neuralnetwork.model.NeuralNetwork")
                && MAIN_OPERATIONS.contains(joinPoint.getSignature().getName()) ? Level.INFO : Level.FINE;
        logger.log(level, "[Logging] -> {0}", method);
        try {
            Object result = joinPoint.proceed();
            logger.log(level, "[Logging] <- {0}", method);
            return result;
        } catch (Throwable exception) {
            logger.log(level, "[Logging] !! {0}: {1}",
                    new Object[]{method, exception.getClass().getSimpleName()});
            throw exception;
        }
    }
}
