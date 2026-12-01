# Lecture 23 - Neural Networks for Binary Classification

In Lecture 21, we used temperature and occupancy to estimate the probability that a building would have high electricity demand. A logistic regression model turned a weighted sum of features into a probability. Lecture 22 changed how we fitted its weights, but not what the model could represent. If its score was linear in the original inputs, its decision boundary remained linear regardless of how well we optimized the weights.

Consider a building whose electricity demand becomes high on both very cold days, when heating is needed, and very hot days, when cooling is needed. At moderate temperatures, demand is usually lower. Even with temperature as the only input, the relationship is not simply “higher temperature means greater probability.” A useful classifier may need to recognize two different conditions and combine them.

We could supply hand-designed nonlinear basis functions, as in Lecture 17. A neural network takes another step: it **learns the features as well as the weights that combine them**. We will develop this idea using a feed-forward network with one hidden layer and a single binary output. The probability model and loss remain familiar; the main change is the function used to produce the score.

:::{admonition} Guiding question
:class: tip

What changes when a binary classifier learns its own features instead of relying on features that we chose in advance?
:::

## Learning objectives

After completing this lecture, you should be able to:

1. Explain how hidden units act as learned nonlinear features for a binary classifier.
2. Identify a network's inputs, hidden units, weights, biases, output score, and predicted probability.
3. Calculate a forward pass through a small network and apply a probability threshold to predict a label.
4. Explain why nonlinear hidden activations matter, even when the output already uses a sigmoid.
5. Connect a neural network's binary output to a Bernoulli likelihood and binary cross-entropy.
6. Distinguish evaluating a trained network from training its parameters, and explain the different roles of backpropagation and the optimizer without deriving either algorithm.

## From fixed features to learned features

Recall the binary classifier

$$
y(\mathbf x)=\sigma\!\left(w_0+\sum_{j=1}^{M}w_j\phi_j(\mathbf x)\right),
\qquad
\sigma(a)=\frac{1}{1+e^{-a}}.
$$

Here $\mathbf x$ is an input vector, $\phi_j(\mathbf x)$ is its $j$th feature, $w_j$ is that feature's coefficient, and $w_0$ is the intercept. The output $y(\mathbf x)$ is the modeled probability of the positive class, $t=1$. There are $M$ nonconstant features in this expression.

When we supplied polynomial or Gaussian basis functions, we chose how to transform the inputs before fitting the coefficients. For example, adding $x^2$ could help a temperature-only classifier give high probabilities at both ends of the temperature range. That is still a useful approach, but selecting suitable features becomes more difficult when many inputs interact.

A **hidden unit** computes a feature whose parameters are fitted from the training data. One hidden unit might respond strongly to one combination of temperature and occupancy; another might respond to a different combination. The output combines these responses to predict the class probability. We do not provide a separate training label for every hidden unit: the observed class labels guide the fitting of the whole network.

This is the connection to our earlier models. We still transform inputs into features and combine those features into a score. The difference is that the transformation itself now contains adjustable parameters.

## Constructing a network with one hidden layer

Let the input have $D$ components, $\mathbf x=(x_1,\ldots,x_D)^{\mathsf T}$. Choose $M$ hidden units. Unit $j$ first computes a weighted sum and then applies an activation function:

$$
a_j(\mathbf x)=w_{j0}^{(1)}+\sum_{i=1}^{D}w_{ji}^{(1)}x_i,
\qquad
z_j(\mathbf x)=h(a_j(\mathbf x)),
\qquad j=1,\ldots,M.
$$

The quantities have specific roles:

- $w_{ji}^{(1)}$ is the weight from input component $i$ to hidden unit $j$.
- $w_{j0}^{(1)}$ is the bias of hidden unit $j$; it is added once, rather than multiplied by a varying input.
- $a_j$ is the unit's score before the activation function.
- $h$ is the hidden activation function, and $z_j$ is the resulting hidden-unit output.

The superscript $(1)$ identifies the **first layer of weights**, not a training iteration. The hidden outputs $z_1,\ldots,z_M$ form the feature vector supplied to the next layer. Here $z_j$ means a hidden-unit output, not the effective target $z_n$ used in Lecture 22's IRLS calculation.

For our examples, we will use the familiar sigmoid as the hidden activation, $h(a)=\sigma(a)$. It smoothly converts each hidden score into a number between zero and one. Other nonlinear activations can be used, but we do not need a catalogue of them to understand the network. Importantly, a sigmoid hidden output is **not automatically a class probability**: it is an intermediate feature, not an observed label or the final prediction.

### Combining the hidden units into a binary prediction

The output layer forms another weighted sum,

$$
a_{\mathrm{out}}(\mathbf x)
=w_0^{(2)}+\sum_{j=1}^{M}w_j^{(2)}z_j(\mathbf x),
$$

where $w_j^{(2)}$ is the weight from hidden unit $j$ to the output, and $w_0^{(2)}$ is the output bias. The superscript $(2)$ identifies the second layer of weights. There is only **one output unit**, because we are modeling one binary label.

Finally, apply the output sigmoid:

$$
\boxed{y(\mathbf x;\mathbf w)=\sigma(a_{\mathrm{out}}(\mathbf x))
=p(t=1\mid\mathbf x,\mathbf w).}
$$

Here $\mathbf w$ collects **all** the network's weights and biases, including those inside the hidden layer. The probability of $t=0$ is $1-y(\mathbf x;\mathbf w)$; we do not need a second output to represent it. We use a semicolon in $y(\mathbf x;\mathbf w)$ only to separate the input from the adjustable parameters.

Combining the stages gives the complete function:

$$
y(\mathbf x;\mathbf w)
=\sigma\!\left[
w_0^{(2)}+
\sum_{j=1}^{M}w_j^{(2)}
h\!\left(w_{j0}^{(1)}+\sum_{i=1}^{D}w_{ji}^{(1)}x_i\right)
\right].
$$

Read this expression from the inside outward. Each hidden unit receives the input, computes its own score, and transforms it using $h$. The output unit combines those transformed values and uses a sigmoid to produce a probability. The **forward pass**, or forward propagation, is simply the evaluation of these stages for given inputs and parameter values.

~~~{figure} images/binary-network-architecture.svg
:name: binary-network-architecture
:alt: A fully connected network has inputs x1 through xD, hidden units z1 through zM, and one sigmoid output y. Fixed-one nodes x0 and z0 supply bias connections. Selected arrows are labeled with the layer-specific weights from the equations.
:width: 100%

A feed-forward architecture in the style of Bishop's Figure 5.1, specialized to one binary output. Each input connects to every hidden unit, and each hidden unit connects to the output; ellipses stand for additional units. The highlighted connection from input $i$ to hidden unit $j$ carries $w_{ji}^{(1)}$, while the connection from hidden unit $j$ to the output carries $w_j^{(2)}$. The orange dashed connections supply the biases. This schematic shows the general architecture; the worked example below uses only one input and two hidden units.
~~~

The constant nodes $x_0=1$ and $z_0=1$ make the bias terms visible. A weight $w_{j0}^{(1)}$ on the constant input adds the hidden bias $w_{j0}^{(1)}\times1=w_{j0}^{(1)}$. Similarly, the connection from $z_0=1$ adds the output bias $w_0^{(2)}$. These constant nodes do not add observed measurements or learned hidden features; their outgoing weights, not the constants themselves, are fitted.

The name **feed-forward** means that the calculation proceeds from inputs toward outputs without returning through a directed cycle. These arrows describe computations. They are not, by themselves, the conditional-probability factorization of a Bayesian network from Lecture 16: once $\mathbf x$ and $\mathbf w$ are fixed, the hidden outputs are deterministic numbers.

### Layers and parameter counts

We will describe this architecture as having **one hidden layer**. Counting layers of adjustable weights, it is a two-layer network: one input-to-hidden layer and one hidden-to-output layer. The input values themselves are not fitted parameters.

For $D$ inputs and $M$ hidden units, the first layer has $DM$ connection weights and $M$ biases, or $M(D+1)$ parameters. The single output has $M$ connection weights and one bias. The total is therefore

$$
\boxed{\text{Number of fitted parameters}=M(D+1)+(M+1).}
$$

For one input and two hidden units, this gives $2(1+1)+(2+1)=7$ parameters. The choice of two hidden units is an architectural **hyperparameter** and the seven numerical weights and biases are **parameters**, using the distinction from Lecture 11.

Hidden-unit numbering is arbitrary. Swapping two hidden units, together with their incoming weights, biases, and outgoing weights, leaves the network's prediction unchanged. Thus different parameter vectors can represent the same input-output function. A hidden unit's position in a drawing does not give it a unique physical meaning.

## A worked forward pass for high electricity demand

Return to the building example and let $x$ be a scaled temperature measured relative to its comfortable operating range. Negative values indicate colder conditions, positive values warmer conditions, and $x=0$ the middle of the range. This example uses temperature alone so that we can see each calculation clearly.

Choose two sigmoid hidden units and an output score as follows:

$$
\begin{aligned}
a_1(x)&=-4x-4, & z_1(x)&=\sigma(a_1(x)),\\
a_2(x)&=4x-4, & z_2(x)&=\sigma(a_2(x)),\\
a_{\mathrm{out}}(x)&=-4+8z_1(x)+8z_2(x),
& y(x)&=\sigma(a_{\mathrm{out}}(x)).
\end{aligned}
$$

The seven parameters are the two input weights $-4$ and $4$, the two hidden biases $-4$ and $-4$, the two output weights $8$ and $8$, and the output bias $-4$. These values are **chosen to illustrate the mapping**, not estimated from a real building dataset.

The first hidden unit responds strongly to sufficiently cold conditions because decreasing $x$ increases $-4x-4$. The second responds strongly to sufficiently warm conditions because increasing $x$ increases $4x-4$. The output combines both responses, allowing either condition to increase the predicted probability of high demand.

For a warm input $x=2$, first calculate the two hidden scores:

$$
a_1(2)=-4(2)-4=-12,
\qquad
a_2(2)=4(2)-4=4.
$$

Next, transform those scores into hidden outputs:

$$
z_1(2)=\frac{1}{1+e^{12}}\approx0.000006,
\qquad
z_2(2)=\frac{1}{1+e^{-4}}\approx0.982014.
$$

The first feature is almost inactive and the second is strongly active. Their weighted combination gives

$$
a_{\mathrm{out}}(2)
=-4+8(0.000006)+8(0.982014)
\approx3.8562.
$$

The final sigmoid produces

$$
y(2)=\frac{1}{1+e^{-3.8562}}\approx0.9793.
$$

This is the model's estimated probability of high demand for this input. Under a $0.5$ threshold, we predict $t=1$. It is not a guarantee that a particular day will have high demand; that interpretation would require evidence that this illustrative model is appropriate for the building.

~~~{figure} images/hidden-features-binary-probability.svg
:name: hidden-features-binary-probability
:alt: The cold-sensitive hidden feature decreases with scaled temperature and the warm-sensitive feature increases. Their combined output gives high class probabilities at both temperature extremes and a low probability in the middle, crossing the 0.5 threshold twice.
:width: 1000px

Two nonlinear features can combine into a probability pattern that is not monotonic in the original input. These curves use the illustrative weights above; they do not show a fit to measured data. The dashed line is the $0.5$ decision threshold.
~~~

At $x=-2$, the hidden-unit roles reverse and the high-demand probability is also approximately $0.9793$. At $x=0$, both hidden outputs are small and the predicted probability is approximately $0.0238$. A single linear score in $x$ followed by a sigmoid cannot produce this low-in-the-middle, high-at-both-ends pattern: its probability is monotonic in $x$ or constant.

The point is not that the network discovers a unique “cold neuron” and “hot neuron” when trained. We selected interpretable weights for this example. In fitted networks, several hidden units can work together in ways that do not correspond neatly to named physical conditions.

## Why the hidden nonlinearity matters

We already use a sigmoid at the output, so why not leave the hidden units linear? Consider one input and two hidden units, but replace their hidden activation by the identity function, $h(a)=a$. Write their scores as $a_1=b_1+u_1x$ and $a_2=b_2+u_2x$. Here $b_1,b_2$ are hidden biases and $u_1,u_2$ are input-to-hidden weights. The output score becomes

$$
\begin{aligned}
a_{\mathrm{out}}(x)
&=w_0^{(2)}+w_1^{(2)}(b_1+u_1x)+w_2^{(2)}(b_2+u_2x)\\
&=\underbrace{\big(w_0^{(2)}+w_1^{(2)}b_1+w_2^{(2)}b_2\big)}_{\text{one combined intercept}}
+\underbrace{\big(w_1^{(2)}u_1+w_2^{(2)}u_2\big)}_{\text{one combined slope}}x.
\end{aligned}
$$

Despite the extra parameters, this is still a linear score in $x$. Applying the final sigmoid gives ordinary logistic regression in that original input. The same principle holds with more inputs and more layers: composing affine transformations without nonlinear hidden activations still gives an affine transformation.

With nonlinear hidden units, the output score is linear in the **hidden features**, but generally nonlinear in the original inputs. The $0.5$ boundary is still defined by $a_{\mathrm{out}}(\mathbf x)=0$, because the output sigmoid has not changed. What changes is the shape of that set in the original input space. It can now have multiple threshold crossings in one dimension or a curved boundary in higher dimensions.

This extends the earlier fixed-basis-function idea rather than contradicting it. Logistic regression with carefully chosen nonlinear features can also have a nonlinear boundary in the original inputs. A network makes those features adjustable during fitting.

## The same Bernoulli likelihood and binary cross-entropy

The hidden layer changes how we calculate $y$, not the meaning of the binary target. Let $t\in\{0,1\}$ denote the observed label, with $t=1$ for high demand. Given an input and the network parameters, use

$$
p(t\mid\mathbf x,\mathbf w)
=y(\mathbf x;\mathbf w)^t\,[1-y(\mathbf x;\mathbf w)]^{1-t}.
$$

When $t=1$, the probability of the observed label is $y$; when $t=0$, it is $1-y$. For a labeled training set $\mathcal D=\{(\mathbf x_n,t_n)\}_{n=1}^{N}$, define $y_n=y(\mathbf x_n;\mathbf w)$. Conditional independence of labels given their inputs and the shared parameters gives

$$
p(\mathbf t\mid\mathbf X,\mathbf w)
=\prod_{n=1}^{N}y_n^{t_n}(1-y_n)^{1-t_n},
$$

where $\mathbf t$ collects the observed labels and $\mathbf X$ collects their inputs. Taking the negative natural logarithm gives the total binary cross-entropy:

$$
\boxed{E(\mathbf w)
=-\sum_{n=1}^{N}\left[t_n\log y_n+(1-t_n)\log(1-y_n)\right].}
$$

This is the same form as Lecture 21. What is new is that changing a hidden-layer weight also changes the features, which changes $y_n$ and therefore the loss. Maximum likelihood fits all the hidden-layer and output-layer parameters through their effect on the probabilities of the observed labels.

For one day with observed label $t=1$, a model probability of $0.9$ contributes $-\log(0.9)\approx0.1054$ nats to the loss. A probability of $0.1$ contributes $-\log(0.1)\approx2.3026$ nats. Both the direction and confidence of a prediction matter. The thresholded label is useful for making a decision, but training uses the probability, not the hard $0/1$ decision.

## What training changes

In the worked example, the seven parameter values were given. A forward pass only evaluated the resulting function: it did not learn anything. During training, the inputs and observed labels stay fixed while the model adjusts its parameters to reduce cross-entropy. In particular, the hidden units are not frozen features: their incoming weights and biases change along with the output coefficients.

To make these adjustments, an optimizer needs the gradient of the loss with respect to every fitted parameter. We have already used gradients for this purpose in earlier lectures. The new question is how to calculate them when a parameter influences the prediction through several intermediate calculations.

Consider the input weight of the cold-sensitive hidden unit in our building example. Changing that weight can change the unit's score $a_1$, which changes its hidden output $z_1$. That change then affects the output score $a_{\mathrm{out}}$, the predicted probability $y$, and ultimately the cross-entropy loss. To find how the loss responds to this weight, we must account for that whole sequence of dependencies. The observed label is attached to the final prediction, but it must also guide the weights inside the hidden layer.

This is precisely the kind of problem addressed by the **chain rule**: it connects changes in a composed function to changes in the intermediate quantities. We already used it when differentiating logistic regression in Lecture 21. A network introduces more intermediate quantities and more weights, but does not require a different differentiation rule. The practical challenge is to organize the calculation efficiently, because many weights influence the loss through shared parts of the network.

**Backpropagation** is the procedure that organizes this gradient calculation. After a forward pass has produced the prediction and loss, it works backward through the output and hidden layers, calculating how changes in their intermediate quantities affect the loss. It reuses these calculations to obtain gradients for the weights and biases throughout the network. The word *backward* refers to the order of this derivative calculation: the model still makes its prediction by passing the input forward.

:::{admonition} Where backpropagation fits
:class: important

**Backpropagation computes the gradients, and the optimizer uses those gradients to update the parameters.** It is not a new loss function or another name for gradient descent.
:::

The pieces now fit together: a forward pass supplies the probabilities, the observed labels determine the loss, backpropagation supplies the gradients, and the familiar optimizer updates the parameters. Repeating this process allows the hidden features and their output coefficients to be learned together. There is no need to invent separate target labels for the hidden units.

Unlike the fixed-feature logistic model, the loss for a network is generally not convex in all its parameters jointly. Different initial values can consequently lead to different fitted solutions, and adding a hidden layer does not supply a closed-form estimator or guarantee a global optimum.

At prediction time, the fitted parameters are held fixed and we need only the forward pass. No observed label, loss calculation, or parameter update is needed to predict the probability for a new input.

### Choosing network size and evaluating predictions

Adding hidden units increases the number of features the network can learn, but it also increases the number of fitted parameters. A lower training loss alone does not establish that the extra flexibility is useful. Keep the train/validation/test distinction from Lecture 11: fit the weights on training data, use validation data to compare architectural choices such as hidden-layer width, and reserve the test set for the final assessment. Any preprocessing must likewise be fitted on the training data only.

The model's probability and its decision threshold remain separate choices. We use $0.5$ in this lecture, but applications with unequal consequences for missed alerts and false alarms may use another threshold selected without tuning on the test set. Neither a more elaborate architecture nor a high predicted probability removes the need to evaluate the classifier on representative unseen data.

## Practice problems

### Problem 1: A forward pass at a moderate temperature

Use the two-hidden-unit network in the worked example, with input $x=0$.

1. Calculate both hidden scores and hidden outputs.
2. Calculate the output score, the high-demand probability, and the predicted label at threshold $0.5$.
3. If the observed label is actually $t=1$, calculate this observation's contribution to binary cross-entropy. Does evaluating that loss change any weight by itself?

::::{admonition} Solution 1
:class: dropdown

Both hidden scores equal $-4$, so $z_1=z_2=1/(1+e^4)\approx0.017986$. The output score is $-4+8(0.017986)+8(0.017986)\approx-3.7122$. Its sigmoid is approximately $0.0238$, so the model predicts $t=0$.

For an observed positive label, the loss is $-\log(y)\approx3.7364$ nats, using the unrounded probability $y\approx0.02384095$. This is a large loss because the model assigned little probability to the actual outcome. Calculating a prediction or loss does not itself change the weights; an optimization update is a separate operation.
::::

### Problem 2: Removing the hidden nonlinearity

A network has hidden scores $a_1=2x+1$ and $a_2=-x+2$, identity hidden activations $z_j=a_j$, and output $y=\sigma(-3+3z_1+z_2)$.

1. Simplify the output score into a single linear expression in $x$.
2. Find its $0.5$ decision boundary.
3. Can this model assign the positive class at both sufficiently negative and sufficiently positive $x$, but the negative class in between?

::::{admonition} Solution 2
:class: dropdown

The output score is $-3+3(2x+1)+(-x+2)=5x+2$. Thus $y=\sigma(5x+2)$ and the half-probability boundary is $5x+2=0$, or $x=-0.4$. The model chooses the positive class for $x\geq-0.4$. Its probability increases monotonically with $x$, so it cannot produce positive classifications at both extremes with a negative region in between. The identity hidden layer has not expanded the set of possible linear scores.
::::

### Problem 3: Parameters and architecture

Consider a fully connected network with $D=3$ input measurements, $M=4$ hidden units, and one sigmoid output. Every hidden unit and the output unit has a bias.

1. Count the parameters in each layer and in total.
2. How many parameters would there be with five hidden units instead?
3. Which are learned parameters and which is an architectural hyperparameter? Why is one output sufficient for this binary task?

::::{admonition} Solution 3
:class: dropdown

Each of the four hidden units has three input weights and one bias, giving $4(3+1)=16$ first-layer parameters. The output has four weights and one bias, giving $5$ more, for $21$ in total. With five hidden units, there are $5(3+1)+(5+1)=26$ parameters.

The numerical weights and biases are learned parameters. The number of hidden units is an architectural hyperparameter, chosen before a particular fit and compared using validation data. One sigmoid output gives $p(t=1\mid\mathbf x,\mathbf w)=y$; the other class probability is $1-y$, so a second output is unnecessary.
::::

### Problem 4: Identical decisions but different likelihoods

Three training observations have labels $(1,0,1)$. Network A predicts positive-class probabilities $(0.8,0.3,0.8)$, while network B predicts $(0.6,0.4,0.6)$.

1. Give each network's predicted labels using threshold $0.5$.
2. Calculate each network's conditional likelihood of the observed labels and total negative log-likelihood in nats.
3. Which has the lower training loss? Does this establish which network will perform better on new days?

::::{admonition} Solution 4
:class: dropdown

Both networks predict $(1,0,1)$, so both classify these three training examples correctly. Their likelihoods are nevertheless different:

$$
p_A=0.8(1-0.3)(0.8)=0.448,
\qquad
p_B=0.6(1-0.4)(0.6)=0.216.
$$

The total negative log-likelihoods are $-\log(0.448)\approx0.8030$ nats and $-\log(0.216)\approx1.5325$ nats. Network A has the lower training loss because it assigns greater probability to this observed label sequence. These three training results alone do not establish better generalization; that requires evaluation on appropriate held-out observations.
::::

## Reading

Christopher M. Bishop, *Pattern Recognition and Machine Learning*, Chapter 5, pages 225–240, selected material from Sections 5.1–5.2. Section 5.3 on error backpropagation is outside this lecture's scope.

## References

- [Christopher M. Bishop, *Pattern Recognition and Machine Learning* (author-hosted PDF)](https://www.microsoft.com/en-us/research/wp-content/uploads/2006/01/Bishop-Pattern-Recognition-and-Machine-Learning-2006.pdf).
