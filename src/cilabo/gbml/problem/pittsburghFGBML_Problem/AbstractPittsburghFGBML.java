package cilabo.gbml.problem.pittsburghFGBML_Problem;

import org.uma.jmetal.problem.AbstractGenericProblem;
import org.uma.jmetal.problem.Problem;

import cilabo.data.DataSet;
import cilabo.fuzzy.classifier.Classifier;
import cilabo.gbml.solution.michiganSolution.MichiganSolution;
import cilabo.gbml.solution.michiganSolution.MichiganSolution.MichiganSolutionBuilder;
import cilabo.gbml.solution.pittsburghSolution.PittsburghSolution;
import cilabo.gbml.solution.util.attribute.NumberOfWinner;

public abstract class AbstractPittsburghFGBML <pittsburghSolutionObject extends PittsburghSolution<michiganSolution>,
		michiganSolution extends MichiganSolution<?>>
		extends AbstractGenericProblem <pittsburghSolutionObject> implements Problem<pittsburghSolutionObject>{

	protected DataSet<?> train;
	protected MichiganSolutionBuilder<michiganSolution> michiganSolutionBuilder;

	/** 識別方式
	 * @see cilabo.fuzzy.classifier.classification */
	protected Classifier<michiganSolution> classifier;

	/** Constructor */
	public AbstractPittsburghFGBML(
			int numberOfVariables,
			int numberOfObjectives,
			int numberOfConstraints,
			DataSet<?> train,
			MichiganSolutionBuilder<michiganSolution> michiganSolutionBuilder,
			Classifier<michiganSolution> classifier) {
		setNumberOfVariables(numberOfVariables);
		setNumberOfObjectives(numberOfObjectives);
		setNumberOfConstraints(numberOfConstraints);
		this.train = train;
		this.michiganSolutionBuilder = michiganSolutionBuilder;
		this.classifier = classifier;
	}


	public void removeNoWinnerMichiganSolution(pittsburghSolutionObject solution) {
		int before = solution.getNumberOfVariables();
		if (before == 0) {
			throw new ArithmeticException("This PittsburghSolution has no michiganSolution");
		}
		String winnerKey = new NumberOfWinner<michiganSolution>().getAttributeId();
		for (int i = before - 1; i >= 0; i--) {
			int wins = (int) solution.getVariable(i).getAttribute(winnerKey);
			if (wins < 1) {
				solution.removeVariable(i);
			}
		}
		int after = solution.getNumberOfVariables();
		if (after == 0) {
			throw new ArithmeticException("PittsburghSolution has no winner michiganSolution");
		}
		if (after != before) {
			// Removing a tied rule can change predictions and all dependent attributes.
			evaluate(solution);
		}
	}

	public DataSet<?> getTrain() {
		return train;
	}

	public MichiganSolutionBuilder<michiganSolution> getMichiganSolutionBuilder() {
		return michiganSolutionBuilder;
	}

	public Classifier<michiganSolution> getClassifier() {
		return classifier;
	}
}
