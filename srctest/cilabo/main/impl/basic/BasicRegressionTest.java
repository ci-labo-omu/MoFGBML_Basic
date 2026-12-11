package cilabo.main.impl.basic;

import static org.junit.Assert.*;

import java.lang.reflect.Proxy;
import java.util.ArrayList;
import java.util.Arrays;
import java.util.Collections;
import java.util.HashMap;
import java.util.HashSet;
import java.util.LinkedHashSet;
import java.util.List;
import java.util.Map;
import java.util.Set;

import org.apache.commons.lang3.tuple.Pair;
import org.junit.Test;
import org.uma.jmetal.solution.integersolution.impl.DefaultIntegerSolution;
import org.uma.jmetal.util.SolutionListUtils;

import cilabo.data.AttributeVector;
import cilabo.data.DataSet;
import cilabo.data.pattern.impl.Pattern_Basic;
import cilabo.fuzzy.classifier.classification.impl.SingleWinnerRuleSelection;
import cilabo.fuzzy.classifier.impl.Classifier_basic;
import cilabo.fuzzy.knowledge.Knowledge;
import cilabo.fuzzy.knowledge.factory.HomoTriangleKnowledgeFactory;
import cilabo.fuzzy.knowledge.membershipParams.Parameters;
import cilabo.fuzzy.rule.consequent.classLabel.impl.ClassLabel_Basic;
import cilabo.gbml.problem.pittsburghFGBML_Problem.impl.PittsburghFGBML_Basic;
import cilabo.gbml.problem.pittsburghFGBML_Problem.impl.PittsburghFGBML_ObjectiveFunction2;
import cilabo.gbml.solution.michiganSolution.MichiganSolution;
import cilabo.gbml.solution.michiganSolution.MichiganSolution.MichiganSolutionBuilder;
import cilabo.gbml.solution.pittsburghSolution.impl.PittsburghSolution_Basic;
import cilabo.gbml.solution.util.attribute.ErroredPatternsAttribute;
import cilabo.gbml.solution.util.attribute.NumberOfClassifierPatterns;
import cilabo.gbml.solution.util.attribute.NumberOfWinner;

public class BasicRegressionTest {
    private static DataSet<Pattern_Basic> trainingFold() {
        DataSet<Pattern_Basic> data = new DataSet<>(4, 1, 2);
        int[] labels = {0, 1, 1, 0};
        for (int i = 0; i < labels.length; i++) {
            data.addPattern(new Pattern_Basic(i, new AttributeVector(new double[] {i}),
                    new ClassLabel_Basic(labels[i])));
        }
        return data;
    }

    // Keep predictions controlled while using the production classifier and objectives.
    private static MichiganSolution<?> rule(int label, double... scores) {
        Map<Object, Object> attributes = new HashMap<>();
        ClassLabel_Basic classLabel = new ClassLabel_Basic(label);
        return (MichiganSolution<?>) Proxy.newProxyInstance(MichiganSolution.class.getClassLoader(),
                new Class<?>[] {MichiganSolution.class}, (self, method, args) -> {
                    switch (method.getName()) {
                    case "getClassLabel": return classLabel;
                    case "getAttribute": return attributes.get(args[0]);
                    case "setAttribute": attributes.put(args[0], args[1]); return null;
                    case "getRuleLength": return 1;
                    case "getVariablesArray": return new int[] {1};
                    case "getFitnessValue":
                        return scores[(int) ((AttributeVector) args[0]).getAttributeValue(0)];
                    default: throw new UnsupportedOperationException(method.getName());
                    }
                });
    }

    @SuppressWarnings("unchecked")
    private static PittsburghSolution_Basic<MichiganSolution<?>> solution(List<MichiganSolution<?>> rules) {
        MichiganSolutionBuilder<MichiganSolution<?>> builder =
                (MichiganSolutionBuilder<MichiganSolution<?>>) Proxy.newProxyInstance(
                        MichiganSolutionBuilder.class.getClassLoader(), new Class<?>[] {MichiganSolutionBuilder.class},
                        (self, method, args) -> {
                            if ("createMichiganSolutions".equals(method.getName())) return rules;
                            throw new UnsupportedOperationException(method.getName());
                        });
        return new PittsburghSolution_Basic<>(rules.size(), 2, 0, builder,
                new Classifier_basic<>(new SingleWinnerRuleSelection<>()));
    }

    private static PittsburghSolution_Basic<MichiganSolution<?>> tiedSolution() {
        // The third rule never wins, but its tie with the second rejects row 2.
        return solution(Arrays.asList(rule(0, .9, .1, .1, .9),
                rule(1, .1, .9, .8, .1), rule(0, .1, .1, .8, .1)));
    }

    @Test
    public void removingATiedRuleUpdatesErrorAndLearningAttributes() {
        PittsburghFGBML_Basic<MichiganSolution<?>> problem =
                new PittsburghFGBML_Basic<>(3, 2, 0, trainingFold(), null, null);
        PittsburghSolution_Basic<MichiganSolution<?>> solution = tiedSolution();
        problem.evaluate(solution);
        assertArrayEquals(new double[] {.25, 3}, solution.getObjectives(), 0);
        assertEquals(1, ((List<?>) solution.getAttribute(new ErroredPatternsAttribute<>().getAttributeId())).size());

        problem.removeNoWinnerMichiganSolution(solution);

        assertEquals(2, solution.getNumberOfVariables());
        assertArrayEquals(new double[] {0, 2}, solution.getObjectives(), 0);
        assertTrue(((List<?>) solution.getAttribute(new ErroredPatternsAttribute<>().getAttributeId())).isEmpty());
        for (MichiganSolution<?> rule : solution.getVariables()) {
            assertEquals(2, rule.getAttribute(new NumberOfWinner<>().getAttributeId()));
            assertEquals(2, rule.getAttribute(new NumberOfClassifierPatterns<>().getAttributeId()));
        }
    }

    @Test
    public void pruningReevaluatesTheActualRuleInterpretationObjective() {
        DataSet<Pattern_Basic> train = trainingFold();
        new HomoTriangleKnowledgeFactory(new Parameters(train)).create2_3_4_5();
        try {
            PittsburghFGBML_ObjectiveFunction2<MichiganSolution<?>> problem =
                    new PittsburghFGBML_ObjectiveFunction2<>(3, 2, 0, train, null, null);
            PittsburghSolution_Basic<MichiganSolution<?>> solution = tiedSolution();
            problem.evaluate(solution);
            assertEquals(.25, solution.getObjective(0), 0);
            assertEquals(2 + 3 * (double) 1e-4f, solution.getObjective(1), 1e-12);

            problem.removeNoWinnerMichiganSolution(solution);

            assertEquals(0, solution.getObjective(0), 0);
            assertEquals(2 + 2 * (double) 1e-4f, solution.getObjective(1), 1e-12);
        } finally {
            Knowledge.getInstance().clear();
        }
    }

    @Test
    public void unchangedRulesKeepTheirObjectiveWithoutAnExtraEvaluation() {
        DataSet<Pattern_Basic> train = trainingFold();
        new HomoTriangleKnowledgeFactory(new Parameters(train)).create2_3_4_5();
        try {
            final int[] evaluations = {0};
            PittsburghFGBML_ObjectiveFunction2<MichiganSolution<?>> problem =
                    new PittsburghFGBML_ObjectiveFunction2<MichiganSolution<?>>(2, 2, 0, train, null, null) {
                        @Override
                        public void evaluate(PittsburghSolution_Basic<MichiganSolution<?>> solution) {
                            evaluations[0]++;
                            super.evaluate(solution);
                        }
                    };
            PittsburghSolution_Basic<MichiganSolution<?>> solution = solution(Arrays.asList(
                    rule(0, .9, .1, .1, .9), rule(1, .1, .9, .9, .1)));
            problem.evaluate(solution);
            double[] objectives = solution.getObjectives().clone();

            problem.removeNoWinnerMichiganSolution(solution);

            assertEquals(1, evaluations[0]);
            assertArrayEquals(objectives, solution.getObjectives(), 0);
            assertEquals(2 + 2 * (double) 1e-4f, solution.getObjective(1), 1e-12);
        } finally {
            Knowledge.getInstance().clear();
        }
    }

    @Test
    public void pruningRejectsAnEmptyClassifier() {
        PittsburghFGBML_Basic<MichiganSolution<?>> problem =
                new PittsburghFGBML_Basic<>(0, 2, 0, trainingFold(), null, null);
        assertThrows(ArithmeticException.class,
                () -> problem.removeNoWinnerMichiganSolution(solution(Collections.emptyList())));
    }

    @Test
    public void pruningRejectsAClassifierWithNoWinningRule() {
        PittsburghFGBML_Basic<MichiganSolution<?>> problem =
                new PittsburghFGBML_Basic<>(2, 2, 0, trainingFold(), null, null);
        PittsburghSolution_Basic<MichiganSolution<?>> solution = solution(Arrays.asList(
                rule(0, .9, .9, .9, .9), rule(1, .9, .9, .9, .9)));
        problem.evaluate(solution);
        assertThrows(ArithmeticException.class, () -> problem.removeNoWinnerMichiganSolution(solution));
    }

    @Test
    public void partitionedArchiveMatchesWholeArchiveRanking() {
        for (int size : new int[] {0, 1, 37, 99, 100, 101, 208}) {
            for (int shape = 0; shape < 4; shape++) {
                Set<DefaultIntegerSolution> archive = new LinkedHashSet<>();
                for (int i = 0; i < size; i++) {
                    DefaultIntegerSolution solution = new DefaultIntegerSolution(
                            Collections.singletonList(Pair.of(0, size)), 2, 0);
                    solution.setVariable(0, i);
                    // Mixed fronts, all nondominated, a dominance chain, and equal objectives.
                    solution.setObjective(0, shape == 0 ? i * 3 % 17 : shape == 3 ? 1 : i);
                    solution.setObjective(1, shape == 0 ? i * 7 % 13 : shape == 1 ? size - i : shape == 3 ? 1 : i);
                    archive.add(solution);
                }
                List<DefaultIntegerSolution> expected = archive.isEmpty() ? Collections.emptyList()
                        : SolutionListUtils.getNonDominatedSolutions(new ArrayList<>(archive));
                List<DefaultIntegerSolution> actual = MoFGBML_Basic_Main.archiveFront(archive);
                assertEquals("size " + size + ", shape " + shape, new HashSet<>(expected), new HashSet<>(actual));
                assertEquals(expected.size(), actual.size());
                assertEquals(size, archive.size());
            }
        }
    }
}

