# Quantum-Assisted Trainable-Embedding Physics-Informed Neural Networks for Parabolic PDEs

### Ban Q. Tran, Nahid Binandeh Dehaghani, Rafal Wisniewski, Susan Mengel, and A. Pedro Aguiar

Abstract — Physics-informed neural networks (PINNs) have Despite encouraging results for nonlinear and coupled emerged as a powerful framework for solving partial differsystems, a systematic investigation of embedding strategies ential equations (PDEs) by embedding governing physical laws for parabolic PDEs remains limited. Parabolic equations, directly into the training objective. Recent advances in quantum machine learning have motivated hybrid quantum–classical such as the Heat equation, model diffusion-driven dynamics extensions aimed at enhancing representational capacity while and serve as fundamental benchmarks for time-dependent remaining compatible with near-term quantum hardware. In spatiotemporal learning methods. In this study, we adapt this work, we investigate trainable embedding strategies within a quantum-assisted trainable-embedding framework to solve quantum-assisted PINNs for solving parabolic PDEs, using oneoneand two-dimensional Heat equations. and two-dimensional Heat equations as canonical benchmarks. We introduce two quantum-assisted architectures that differ in This work builds upon our recent work on hybrid QPINN their embedding components. In the first approach, a classical framework for time-dependent parabolic PDEs [2]. In that feed-forward neural network generates trainable feature maps study, classical neural networks were employed exclusively for quantum data encoding (FNN-TE-QPINN). In the second, for input embedding, while variational quantum circuits perthe embedding stage is realized entirely by a parameterized quantum circuit (QNN-TE-QPINN), yielding a fully quantum formed nonlinear transformation. The present work extends feature map. Our findings emphasize the critical role of embedthat framework by systematically investigating embedding ding design and support hybrid quantum–classical approaches design within quantum-assisted PINNs. In particular, we for parabolic PDE modeling in the NISQ era. introduce and compare hybrid classical embedding and fully quantum embedding strategies under identical variational I. I NTRODUCTION circuit and training configurations, enabling a controlled evaluation of their impact on convergence, accuracy, and The integration of quantum computing into scientific parameter efficiency. A schematic overview of the proposed machine learning has opened new directions for solving learning architecture is provided in Fig. 1. The primary complex differential equations. In particular, hybrid quancontributions of this work are as follows: tum–classical strategies [1] have gained attention as a practical pathway for leveraging parameterized quantum circuits

- We investigate quantum-assisted physics-informed within classical optimization frameworks. At the same time, learning for parabolic PDEs and provide comprehensive physics-informed neural networks (PINNs) have established numerical validation on oneand two-dimensional Heat themselves as effective tools for approximating solutions equations. of partial differential equations (PDEs) by incorporating
- We conduct a controlled comparison between hybrid governing laws directly into the loss function. classical embedding and fully quantum embedding Recent developments have combined these two paradigms within a shared variational quantum architecture. by embedding variational quantum circuits into physics-
- We analyze convergence behavior, solution accuracy, informed architectures [2], [3], [4], [5]. Among these and parameter efficiency under realistic NISQ-era simapproaches, trainable-embedding quantum PINNs (TE- ulation constraints. QPINNs) utilize classical or quantum feature maps to encode
- We demonstrate that hybrid embedding strategies offer input coordinates into quantum states prior to variational improved stability and predictive performance relative

arXiv:2602.14596v1 [quant-ph] 16 Feb 2026 processing. This design enables nonlinear function approxito both classical PINNs and purely quantum embedding mation while remaining compatible with noisy intermediateapproaches. scale quantum (NISQ) devices. • We provide architectural insights into the role of embedding mechanisms in quantum-enhanced PDE solvers.

Ban Q. Tran is with the Department of Computer Science, Texas

The remainder of this paper is organized as follows. Sec-

Tech University, Lubbock, USA, and Department of Computing Fundamentals, FPT University, Hanoi, Vietnam. bantran@ttu.edu - tion II presents the theoretical formulation of the parabolic bantq3@fe.edu.vn PDE problem and introduces the proposed quantum-assisted

Nahid Binandeh Dehaghani is with the Department of Electronic Systems,

learning framework, including the variational circuit struc-

Aalborg University, Aalborg, Denmark nahidbd@es.aau.dk Rafal Wisniewski is with the Department of Electronic Systems, Aalborg

ture, embedding strategies, observable design, and physics-

University, Aalborg, Denmark. raf@es.aau.dk informed optimization procedure. Section III provides

Susan Mengel is with the Department of Computer Science, Texas Tech

comprehensive numerical experiments for oneand two-

University, Lubbock, USA. susan.mengel@ttu.edu A. Pedro Aguiar is with SYSTEC-ARISE, Faculty of Engineering,

dimensional Heat equations, along with a detailed perfor-

University of Porto, Porto, Portugal. pedro.aguiar@fe.up.pt mance comparison between classical PINNs, hybrid FNN-

Here, x denotes spatial coordinates, u ( x , t ) is the unknown field to be approximated, and D represents a differential

[Optimizer Update Parameters](https://arxiv.org/abs/2602.09291) operator involving temporal and spatial derivatives parameterized by physical constants β . The operators B , q , b ,

Compute Loss

and u 0 encode boundary, source, and initial conditions. Our objective is to construct a parametric approximation ˜ u ( x , t ) that minimizes these residuals across the spatiotemporal domain using a hybrid quantum–classical architecture.

### B. Quantum Parametric Representation

Quantum Circuits

The approximate solution is generated from a parameterized quantum circuit whose expectation value defines the scalar field prediction:

Variational Embedding Measurements Layers

u ˜ ( x , t ; θ var , θ emb ) = ⟨ ψ ( x , t ) | O | ψ ( x , t ) ⟩ ,

where the quantum state is prepared as

Collocation Points ⊗ n

| ψ ( x , t ) ⟩ = U var ( θ var ) U enc ( x , t ; θ emb ) | 0 ⟩ .

Here, U enc denotes the input-dependent encoding unitary, U var is a trainable variational unitary acting on n qubits, and O is a Hermitian observable whose expectation value defines the predicted solution. The complete parameter set of the model is therefore given by Θ = ( θ var , θ emb ) , where θ var

and θ emb represent the variational and embedding parameters, respectively. Fig. 1: A hybrid classical quantum trainable embedding physicsinformed neural networks architecture. Classical embedding maps C. Embedding Mechanisms collocation points into angle parameters for a parameterized quantum circuit. The expectation values are used to compute the residual The encoding stage determines how continuous spatiotemloss, which is minimized using a classical optimizer. poral coordinates ( x , t ) are mapped into quantum states prior to variational processing. Since the model output depends TE-QPINNs, and fully quantum QNN-TE-QPINNs. Section on the input exclusively through the encoding unitary, the IV concludes the paper with a summary of findings and structure of this mapping directly affects representational discusses implications for embedding design in quantumcapacity, gradient propagation, and overall learning dynamenhanced PDE solvers, as well as directions for future ics. Let Γ ( x , t ) = [ φ 1 ( x , t ) , . . . , φ n ( x , t )]

⊤

denote a vector of research. rotation angles applied to an n -qubit register. The encoding unitary is defined as II. T HEORY AND M ETHODOLOGY n

U enc ( x , t ; θ emb ) = ∏ R y φ k ( x , t ) , This section presents the mathematical formulation and the

k = 1

proposed quantum-assisted learning framework for solving where R y ( · ) denotes a single-qubit rotation about the y -axis. parabolic partial differential equations. We first introduce The parameters θ the general residual formulation of the governing equation.

emb govern how the angle vector Γ ( x , t ) is generated, and their realization depends on the chosen We then describe the hybrid quantum–classical parametric embedding strategy. representation of the solution, detail the embedding strategies We investigate two alternative mechanisms: under investigation, and finally discuss how architectural isolation enables a controlled evaluation of embedding design.

- Hybrid Classical Embedding (FNN-based). In this configuration, θ emb corresponds to the weights of a classical
- Problem Formulation feed-forward neural network that maps the input coordinates ( x , t ) to the angle vector Γ ( x , t ) . This approach We consider a class of time-dependent parabolic partial enables nonlinear preprocessing in the classical domain differential equations posed on a spatial domain Ω ⊂ R

d

and allows efficient computation of spatial and temporal over a finite time horizon t ∈ [ 0 , T ] . The problem is defined derivatives via automatic differentiation. through its residual representation:

- Fully Quantum Embedding (QNN-based). In this con-   figuration, θ emb represents the trainable parameters of R PDE ( x , t ) : = D u ( x , t ) ; β − q ( x , t ) = 0 , ( x , t ) ∈ Ω × ( 0 , T ] ,   a shallow auxiliary quantum circuit. Expectation values R BC ( x , t ) : = B u ( x , t ) − b ( x , t ) = 0 , ( x , t ) ∈ ∂ Ω × ( 0 , T ] , from this circuit are transformed into rotation parame- R IC ( x ) : = u ( x , 0 ) − u 0 ( x ) = 0 , x ∈ Ω . ters defining U enc . Consequently, both feature generation

and transformation are implemented through quantum The choice of O does not restrict generality; alternative operations, yielding a fully quantum feature map with Hermitian operators or weighted combinations of Pauli obcompact parameterization. servables could be employed to modify the output scaling To ensure a controlled architectural comparison, the downor capture additional structure. However, the tensor-product stream variational circuit U var ( θ var ) and the physics-informed Pauli- Z operator provides a simple, hardware-efficient meatraining objective remain identical across both embedding surement strategy compatible with near-term quantum destrategies. As a result, any observed differences in convervices. For problems requiring multiple output fields, indepengence behavior, approximation accuracy, or stability arise dent observables can be assigned to separate measurement solely from the embedding mechanism. channels, enabling simultaneous prediction of vector-valued quantities. D. Variational Quantum Circuit Design Following the encoding stage, the prepared quantum state F. Physics-Informed Optimization

is processed by a parameterized variational quantum circuit Model training is performed by minimizing a composite (VQC), which forms the trainable quantum component of loss function constructed from residual evaluations at collothe proposed architecture. The purpose of this circuit is to cation points sampled throughout the spatiotemporal domain. transform the input-dependent encoded state into a latent The total objective is defined as quantum representation from which the solution field can L ( θ var , θ emb ) = L PDE + λ BC L BC + λ IC L IC , be extracted through measurement. The variational unitary is parameterized by a set of where λ BC and λ IC are weighting coefficients that balance trainable variables θ var and is shared across all spatiotemthe contributions of boundary and initial constraints. The poral collocation points. This shared structure reduces the individual loss components are given by number of independent quantum parameters and enforces a consistent latent representation across the domain. The

j j 2

variational unitary is constructed as a layered composition of L PDE = ∑ R PDE ( x , t ) , (1)

( x j , t j ) ∈ S

L blocks, U int

var ( θ var ) = U L ( θ L ) · · · U 2 ( θ 2 ) U 1 ( θ 1 ) , where each

j j 2

layer U ℓ ( θ ℓ ) consists of parameterized single-qubit rotations L BC = ∑ R BC ( x , t ) , (2) followed by fixed entangling operations. For a given input ( x j

### , t j

) ∈ S bd

( x , t ) , the full quantum state after encoding and variational

j 2

L IC = ∑ R IC ( x ) . (3) processing is x j

∈ S init

### ⊗ n

| ψ var ( x , t ) ⟩ = U var ( θ var ) U enc ( x , t ; θ emb ) | 0 ⟩ . The collocation sets S int , S bd , and S init correspond to interior, boundary, and initial sampling points, respectively. The predicted solution value u ˜ ( x , t ) is obtained by eval- Spatial and temporal derivatives appearing in R PDE are uating the expectation of a predefined observable O on computed through automatic differentiation applied to the this transformed state. The variational parameters θ var are hybrid computational graph. Gradients with respect to the optimized jointly with the embedding parameters θ emb using variational quantum parameters θ var are evaluated using the physics-informed loss defined in the subsequent subparameter-shift differentiation, while gradients with respect section. By repeatedly applying a shared variational circuit to the embedding parameters θ emb are computed either to differently encoded inputs, the model captures nonlinear classically (for the FNN-based embedding) or via quantum couplings in the solution manifold while preserving a gate gradient rules (for the QNN-based embedding). structure compatible with NISQ-era hardware constraints. The complete parameter set Θ = ( θ var , θ emb ) is optimized E. Observable and Output Mapping jointly using gradient-based methods. By enforcing the gov-

To obtain a scalar field prediction from the transformed erning equation and constraints directly in the objective

quantum state, we evaluate the expectation value of a Herfunction, the model learns a solution that satisfies the PDE

mitian observable. In this work, we define the measurement without requiring labeled solution data. N

### n ( i ) ( i )

operator as O = i = 1

σ z , where σ z denotes the Pauli- Z III. N UMERICAL R ESULTS

operator acting on the i -th qubit. The predicted solution value In this section, we discuss the experimental results of is therefore given by the quantum-assisted learning model applied to the Heat equation, one of the most significant parabolic PDEs in u ˜ ( x , t ) = ⟨ ψ var ( x , t ) | O | ψ var ( x , t ) ⟩ . physics. We use a classical PINN architecture with 4 hidden This tensor-product observable aggregates information across layers of 50 neurons each as the baseline for comparison. all qubits and maps the high-dimensional quantum state to a Regarding the quantum-assisted learning models, we employ real-valued scalar. Since the eigenvalues of Pauli- Z operators two architectural variants of the quantum PINN that differ lie in {− 1 , 1 } , the resulting expectation value is naturally only in their embedding components. In the first architecture, bounded within [ − 1 , 1 ] . This boundedness improves numerthe embedding is a feed-forward neural network with 2 hidical stability during optimization and prevents uncontrolled den layers and 10 neurons per layer. The second architecture growth of the predicted field. utilizes a quantum neural network for embedding, with the

1.00

## 0 RY RX RY RZ RX RY RZ RX RY RZ

0.75 0.75

## 1 RY RX RY RZ RX RY RZ RX RY RZ

0.50 0.50

## 2 RY RX RY RZ [RX](https://arxiv.org/abs/2602.09291) [RY](https://arxiv.org/abs/2602.09291) [RZ](https://arxiv.org/abs/2602.09291) [RX](https://arxiv.org/abs/2602.09291) [RY](https://arxiv.org/abs/2602.09291) RZ

0.25 0.25

## 3 RY RX RY RZ RX RY RZ RX RY RZ

x 0.00 0.00

u(t,x)

−0.25 −0.25

Fig. 2: Variational quantum circuit of the Heat Equation.

−0.50 −0.50

−0.75 −0.75

## 0 RY RX RY RZ RX RY RZ

−1.00

## 1 RY RX RY RZ RX RY RZ

0.0 0.2 0.4 0.6 0.8 t

## 2 [RY](http://pytorch.org/) [RX](http://pytorch.org/) [RY](http://pytorch.org/) RZ RX RY RZ

Fig. 4: Exact solution solved by the RK45 method for the one-

3 RY RX RY RZ RX RY RZ dimensional Heat equation..

a) b)

PINN PINN - | u ref − u pred | 1.00 0.0018

0 0.75 10 0.0016

0.50

Fig. 3: Embedding quantum circuit for the Heat equation. 0.0014

−1

10 0.25 0.0012

−2

10

x 0.00 0.0010

0.0008

Total Loss −3

10 −0.25

number of qubits and layers matching those of the primary 0.0006

−4

−0.50 10 0.0004

−0.75

trainable quantum circuit. For the primary trainable quantum 0.0002

−5

10 −1.00 0.0000 0 20 40 60 80 100 120 140 0.0 0.2 0.4 0.6 0.8

component, both architectures share a standard VQC based Epoch t c) d)

FNN-TE-QPINN FNN-TE-QPINN - | u ref − u pred | 1.00

on a hardware-efficient ansatz (HEA). The specific parame- 0

10 0.002025 0.75 0.001800

−1

10

ters of the variational quantum circuit will be described in 0.50 0.001575

−2

0.25 0.001350 10

detail in the following sections for oneand two-dimensional x 0.00 0.001125

−3

10 0.000900

Total Loss −0.25

cases. −4

0.000675 10 −0.50 0.000450

−5

10 −0.75 0.000225

−1.00 0.000000 0 20 40 60 80 100 120 140 0.0 0.2 0.4 0.6 0.8

### A. Enviroment Setup Epoch t e) f)

QNN-TE-QPINN QNN-TE-QPINN - | u ref − u pred | 1.00 0.00648

0

For the software implementation, Python was chosen 10 0.75 0.00576

0.00504 0.50

−1

as the primary programming language. The deep learning 10 0.00432 0.25 0.00360

−2

x 0.00

library PyTorch [6] was employed to construct classical 10 0.00288

Total Loss −0.25 0.00216

−3

neural networks and optimize loss functions for both classical 10 −0.50 0.00144

−0.75 0.00072

−4

tensors and quantum circuits. For the trainable quantum com- 10 −1.00 0.00000 0 20 40 60 80 100 120 140 0.0 0.2 0.4 0.6 0.8 Epoch t

ponents, we utilized the PennyLane [7] quantum machine learning library by Xanadu to build the circuits, perform Fig. 5: Performance comparison results among PINN, FNN-TE- encoding, and execute measurements to collapse the quantum QPINN, and QNN-TE-QPINN Models for one-dimensional Heat

states into classical bitstrings. In the classical feed-forward equation after 150 training epochs. (a) & (b) The loss function of the PINN model and the absolute error between its solution and the neural network used for embedding, we implemented the RK45 reference solution. (c) & (d) The loss function and absolute tanh activation function to ensure the output remains compaterror of the FNN-TE-QPINN model. (e) & (f) The loss function ible with the input rotation angles θ , which range from − π and absolute error of the QNN-TE-QPINN model. to π . For the primary quantum learning circuit, we employed the L-BFGS optimizer—a Quasi-Newton method available in allows the FNN-TE-QPINN model to outperform the classi- PyTorch—to minimize the objective function. Within the L- cal PINN in terms of solution quality. Leveraging the GPU BFGS configuration, we applied the strong wolfe line search configuration provided by REPACSS, we trained models with condition to ensure optimal step sizes during optimization. up to 8 qubits and 20 layers for the 1D case, and 6 qubits Regarding the hardware for our experiments, we utilized with 15 layers for the 2D case. While the number of qubits a GPU compute node provided by the REmotely-managed and layers could be further scaled using parallel processing Power-Aware Computing Systems and Services (REPACSS) methods such as MPI, we found this to be unnecessary [8]. The node is equipped with dual Intel Xeon Gold 6448Y for the scope of the current study. These values represent processors totaling 64 cores and 512 GB of RAM. Each GPU the maximum parameters that can be simulated on classical compute node features four NVIDIA H100 NVL GPUs, each hardware, given our current configuration. If necessary, these with 94 GB of VRAM and 1.92 TB of local storage. parameters could be further increased by using Message Passing Interface (MPI) for parallel programming. B. Results and Analysis 1) One-dimensional Heat equation: To evaluate the per- The detailed experiments for the Heat equation are diformance of both classical and quantum machine learning vided into two scenarios: one-dimensional (1D) and twomethods, we use the Runge-Kutta 45 (RK45) method to dimensional (2D). Based on the hardware configuration compute a reference solution of the differential equation. described in Section III-A, we utilized 6 qubits for the 1D Fig. 4 illustrates the solution for the one-dimensional Heat case (Fig. 2) and 4 qubits for the 2D case (Fig. 3). Our equation presented as a heatmap, with the time axis t ranging experiments indicate that using at least 2 qubits and 3 layers from 0 to 1 and the spatial axis x ranging from -1 to 1. In

a) PINN b) PINN c) PINN Predicted Solution u ( t , x ) L2 Error: 1.0438E-03 L ∞ Error: 1.8992E-03 1.00 1.00 1.00 0.88 0.0018 0.0018 0.75 0.75 0.75 [0.66](https://arxiv.org/abs/2602.09291) 0.0016 0.0016

0.50 0.50 0.50 0.44 0.0014 0.0014

0.25 0.22 0.25 0.0012 0.25 0.0012

x 0.00 0.00 x 0.00 0.0010

x 0.00 0.0010

0.0008 0.0008 −0.25 −0.22 −0.25 −0.25 0.0006 0.0006 −0.44 −0.50 −0.50 −0.50 0.0004 0.0004 −0.66 −0.75 −0.75 0.0002 −0.75 0.0002 −0.88 −1.00 −1.00 0.0000 −1.00 0.0000 0.0 0.2 0.4 0.6 0.8 0.0 0.2 0.4 0.6 0.8 0.0 0.2 0.4 0.6 0.8 t t t

d) FNN-TE-QPINN e) FNN-TE-QPINN f) FNN-TE-QPINN Predicted Solution u ( t , x ) L2 Error: 9.7227E-04 L ∞ Error: 2.1647E-03 [1.00](http://pytorch.org/) 1.00 1.00 0.88 0.002025 0.002025 0.75 0.75 0.75 0.66 0.001800 0.001800 0.50 0.50 0.44 0.001575 0.50 0.001575

0.25 0.22 0.25 0.001350 0.25 0.001350

x [0.00](https://arxiv.org/abs/1811.04968) 0.00 x 0.00 0.001125 x 0.00 0.001125

−0.25 −0.22 0.000900 0.000900 −0.25 −0.25 0.000675 0.000675 −0.44 −0.50 −0.50 −0.50 0.000450 0.000450 −0.66 −0.75 −0.75 0.000225 −0.75 0.000225 −0.88 −1.00 −1.00 0.000000 −1.00 0.000000 0.0 0.2 0.4 0.6 0.8 0.0 0.2 0.4 0.6 0.8 0.0 0.2 0.4 0.6 0.8 t t t

g) QNN-TE-QPINN h) QNN-TE-QPINN i) QNN-TE-QPINN Predicted Solution u ( t , x ) L2 Error: 3.3843E-03 L ∞ Error: 6.4558E-03 1.00 1.00 0.00648 1.00 0.00648 0.88 0.75 0.75 0.00576 0.75 0.00576 0.66 0.50 0.50 0.00504 0.50 0.00504 0.44 0.00432 0.00432 0.25 0.22 0.25 0.25 0.00360 0.00360

x 0.00 0.00 x 0.00 x 0.00 0.00288 0.00288 −0.25 −0.22 −0.25 −0.25 0.00216 0.00216 −0.50 −0.44 −0.50 0.00144 −0.50 0.00144 −0.66 −0.75 −0.75 0.00072 −0.75 0.00072 −0.88 −1.00 −1.00 0.00000 −1.00 0.00000 0.0 0.2 0.4 0.6 0.8 0.0 0.2 0.4 0.6 0.8 0.0 0.2 0.4 0.6 0.8 t t t

Fig. 6: Inference results of trained PINN, FNN-TE-QPINN, and QNN-TE-QPINN Models for the one-dimensional Heat equation. (a), (b), and (c) The predicted solution, L2 relative error, and L-infinity relative error of the PINN model. (d), (e), and (f) The predicted solution, L2 relative error, and L-infinity relative error of the FNN-TE-QPINN model. (g), (h), and (i) The predicted solution, L2 relative error, and L-infinity relative error of the QNN-TE-QPINN model.

a) b) c) d) t = 0.000 t = 0.039 t = 0.058 t = 0.097

1.00 1.00 0.5 1.00 0.40 1.00

0.75 0.75 0.75 0.35 0.75 0.25 0.8 0.4

0.50 0.50 0.50 0.30 0.50

0.20 0.25 0.6

0.25 0.25 0.25 0.25

0.3

y 0.00 y 0.00 y 0.00 0.20 y 0.00

0.15

−0.25

0.4 u(t,x,y)

−0.25

0.2 u(t,x,y)

−0.25

u(t,x,y) u(t,x,y)

0.15 −0.25

0.10

−0.50 −0.50 −0.50 0.10 −0.50

0.2 0.1 0.05

−0.75 −0.75 −0.75 0.05 −0.75

−1.00 −1.00 −1.00 −1.00 −1.0 −0.5 0.0 0.5 1.0 −1.0 −0.5 0.0 0.5 1.0 −1.0 −0.5 0.0 0.5 1.0 −1.0 −0.5 0.0 0.5 1.0 x x x x

Fig. 7: Exact solution solved by the RK45 method for the two-dimensional Heat equation at time t = 0, t = 0 . 039, t = 0 . 058, and t = 0 . 097.

the 1D scenario, the diffusion coefficient is set to a relatively reached 8 . 9515 × 10

− 6

and 1 . 3406 × 10

− 4

, respectively. From small value of 0 . 01 / π , which corresponds to materials with the loss function plots, it is evident that FNN-TE-QPINN low thermal conductivity. converges at 40 epochs, whereas the classical PINN requires nearly 50 epochs. Both curves exhibit signs of oscilla- Fig. 5 compares the performance of the three modtions (sawtooth patterns). Although QNN-TE-QPINN has els—PINN, FNN-TE-QPINN, and QNN-TE-QPINN after the highest loss among the three models, its curve shows a training 150 epochs—and evaluates their solutions against smooth trajectory, indicating effective learning without signs the exact reference solution obtained via the RK45 method. of overfitting. This smooth represents a significant advantage The results demonstrate that the FNN-TE-QPINN model sigfor this model with its purely quantum embedding componificantly outperforms both the classical PINN and the QNN- nent. In terms of accuracy, the FNN-TE-QPINN exhibited a TE-QPINN. The hybrid approach of combining a classical remarkably low maximum absolute error of 4 . 5431 × 10

− 7

, neural network for embedding with a quantum circuit yielded which is better than the PINN at 5 . 2349 × 10

− 7

and the high precision, with the FNN-TE-QPINN achieving a total QNN-TE-QPINN at 5 . 5036 × 10

− 6

## . Although the QNN-TE- loss of 4 . 8670 × 10

− 6

, while the PINN and QNN-TE-QPINN

a) b)

PINN PINN - (t=0.485)

1.00

0.0576

very positive outcome for an architecture utilizing a purely

0

10 0.75 0.0512

quantum circuit for embedding.

[0.50](https://arxiv.org/abs/2602.09291) 0.0448 2) Two-dimensional Heat equation: In this section, we

−1

10 0.25 0.0384

describe the experimental setup for solving the Heat equation

0.0320

y 0.00

−2

Total Loss 10

in two-dimensional (2D) space. We utilize a parameterized

0.0256

−0.25

Absolute Error

0.0192

quantum circuit consisting of 4 qubits and 10 layers, as

−3 −0.50 10 0.0128

illustrated in Fig. 3. The classical exact solution used as a

−0.75 0.0064 reference was computed using the RK45 method and can be

−4

10 −1.00 0.0000 0 20 40 60 80 100 120 140 −1.00 −0.75 −0.50 −0.25 0.00 0.25 0.50 0.75 1.00

c) Epoch d) x

seen in Fig. 7 at specific time intervals: t = 0, t = 0 . 039,

FNN-TE-QPINN FNN-TE-QPINN - (t=0.485)

1.00

0.00135

t = 0 . 058, and t = 0 . 097. To accommodate the hardware

0.75

[0](http://pytorch.org/)

[10](http://pytorch.org/) 0.00120

constraints and prevent memory overflow, we reduced the

0.50 0.00105 input spatial grid size by a factor of four, resulting in 50

0.25 0.00090

−1

10

points per dimension and the time domain is set to 0 to

[0.00075](https://arxiv.org/abs/1811.04968)

y 0.00

[Total Loss](https://arxiv.org/abs/1811.04968)

0.1, rather than 0 to 1 as in the one-dimensional case. In

0.00060

−0.25

Absolute Error

−2

10 [0.00045](https://www.repacss.org/)

the two-dimensional case, the diffusion coefficient of the

−0.50 0.00030

equation is set to a relatively high value of 2 / π to align

−0.75

−3

0.00015 10 with the short time horizon t . Physically, this coefficient

−1.00 0.00000 0 20 40 60 80 100 120 140 −1.00 −0.75 −0.50 −0.25 0.00 0.25 0.50 0.75 1.00

e) Epoch f) x

corresponds to highly thermally superconductive materials.

QNN-TE-QPINN QNN-TE-QPINN - (t=0.485)

1.00

0

2.6 × 10 0.054

While such a large coefficient poses a significant challenge

0

2.4 × 10 0.75 0.048

0

2.2 × 10

for traditional exact numerical methods like RK45 (due to the

0.50 0.042

0

2 × 10

constraints of finite-difference schemes), it offers a primary

0.036

0

1.8 × 10 0.25

advantage for approximation-based methods such as PINN

0.030

0

1.6 × 10

y 0.00

Total Loss 0.024

and QPINN. The input dataset for the 2D models consists

0

1.4 × 10 −0.25

Absolute Error

0.018

of 2,500 initial-condition points, 9,604 boundary-condition

0

1.2 × 10 −0.50 0.012 points, and 112,896 interior points. In total, 125,000 collo-

−0.75 0.006

0

10

cation points are utilized for training each model. Regarding

−1.00 0.000 0 20 40 60 80 100 120 140 −1.00 −0.75 −0.50 −0.25 0.00 0.25 0.50 0.75 1.00 Epoch x

model complexity, the classical PINN has 271 parameters, while the FNN-TE-QPINN, which combines classical and Fig. 8: Performance comparison results of the PINN, FNN-TE- quantum components, has 8,114 parameters. In contrast, the QPINN, and QNN-TE-QPINN models after 150 training epochs. (a) & (b) The evolution of the loss function during training and QNN-TE-QPINN has the fewest parameters, with only 96. the absolute error of the PINN model at time t = 0.485. (c) & (d) Fig. 8 presents the performance results of the three mod- Results for the FNN-TE-QPINN model. (e) & (f) Results for the els after training for 150 epochs. These results are highly QNN-TE-QPINN model. consistent with the performance trends observed in the onedimensional case for all three models. The FNN-TE-QPINN QPINN—a fully quantum architecture for both embedding demonstrates the most optimal performance, achieving a loss and the primary learning circuit—is often highly anticipated, function value of 1 . 2013 × 10

− 4

. In comparison, the classical it produced the most significant error in this specific case. PINN reaches a loss of 3 . 9738 × 10

− 3

, while the QNN-TE- This detriment may be attributed to the fact that the quantum QPINN exhibits a significantly higher loss function value embedding parameters were not as optimized as those of the of 1 . 6305. Furthermore, the right-hand column of the figure FNN. Interestingly, despite the higher numerical error, the shows the absolute errors for the three models at t = 0 . 485. heatmap for the QNN-TE-QPINN appears visually ”cleaner” The FNN-TE-QPINN yields an exceptionally low maximum and matches the exact solution’s color profile more closely absolute error of only 0.00135. In contrast, the maximum than the other two methods. errors for the PINN and QNN-TE-QPINN models are 0.0576 Fig. 6 illustrates the inference results of the three models. and 0.054, respectively. It is observed that all three models produce solutions that are The accuracy of the three models in solving the equation in close agreement with the reference ground truth. Among is further illustrated in the inference section of Fig. 9. them, the FNN-TE-QPINN achieves the highest accuracy, The predictions from the FNN-TE-QPINN show the closest yielding an L 2 absolute error of 9 . 7227 × 10

− 4

and an L ∞ agreement with the reference solution, achieving an L 2 abso- ( L max ) absolute error of 2 . 1647 × 10

− 3

## . The classical PINN lute error of 7 . 0962 × 10

− 1

and an L ∞ ( L max ) absolute error ranks second, with respective values of 1 . 0438 × 10

− 3

and of 5 . 34 × 10

− 1

## . The classical PINN produces more modest 1 . 8992 × 10

− 3

## . The QNN-TE-QPINN ranks third, with an results, with values of 9 . 6228 × 10

− 1

and 8 . 55 × 10

− 1 , L 2

error of 3 . 3843 × 10

− 3

and an L ∞ error of 6 . 4558 × 10

− 3

. respectively. The QNN-TE-QPINN performs less effectively These results demonstrate that combining classical neural compared to the other two models, with an L 2 error reaching networks with quantum circuits yields exceptional perfor- 8 . 6033 × 10

− 1

and an L ∞ error of 5 . 91 × 10

− 1

. mance in learning the Heat equation, with an average error of In summary, both PINN and QPINN models provide highnearly 0.1%. Although the QNN-TE-QPINN model achieved quality solutions to the Heat equation. The FNN-TE-QPINN, a slightly higher average error of 0.3%, this is considered a featuring an embedding component trained with a neural net-

a) b) c)

PINN - Prediction L2 Error: 9.6228E-01 L∞ Error (max=8.55E-01) 1.0 0.00028 1.0 0.45 1.0 0.45

0.00024 0.40 0.40

0.5 [0.00020](https://arxiv.org/abs/2602.09291) 0.5 0.35 0.5 0.35

0.00016 0.30 0.30

0.00012 0.25 0.25

y 0.0 y 0.0 y 0.0 0.00008 0.20 0.20

u(t,x,y)

0.00004 0.15 0.15 −0.5 0.00000 −0.5 Absolute Error −0.5 Absolute Error

0.10 0.10 −0.00004 0.05 0.05 −0.00008 −1.0 −1.0 0.00 −1.0 0.00 −1.0 −0.5 0.0 0.5 1.0 −1.0 −0.5 0.0 0.5 1.0 −1.0 −0.5 0.0 0.5 1.0 x x x

d) e) f)

FNN-TE-QPINN - Prediction L2 Error: 7.0962E-01 L∞ Error (max=5.34E-01) 1.0 0.0648 1.0 1.0 0.36 0.36 0.0576 0.32 0.32 0.0504 0.5 0.5 0.28 0.5 0.28 0.0432 0.24 0.24 0.0360

y [0.0](https://arxiv.org/abs/1811.04968) y 0.0 0.20 y 0.0 0.20 0.0288

u(t,x,y) 0.16 0.16 0.0216 0.12 0.12 [−0.5](https://www.repacss.org/) 0.0144 −0.5 Absolute Error −0.5 Absolute Error

0.08 0.08 0.0072 0.04 0.04

−1.0 0.0000 −1.0 0.00 −1.0 0.00 −1.0 −0.5 0.0 0.5 1.0 −1.0 −0.5 0.0 0.5 1.0 −1.0 −0.5 0.0 0.5 1.0 x x x

g) h) i)

QNN-TE-QPINN - Prediction L2 Error: 8.6033E-01 L∞ Error (max=5.91E-01) 1.0 1.0 1.0 0.0180 0.405 0.405 0.0144 0.360 0.360 0.5 0.0108 0.5 0.5 0.315 0.315 0.0072 0.270 0.270

y 0.0 0.0036 y 0.0 0.225 y 0.0 0.225

0.0000 u(t,x,y) 0.180 0.180

−0.0036 0.135 0.135 −0.5 −0.5 Absolute Error −0.5 Absolute Error

−0.0072 0.090 0.090

0.045 0.045 −0.0108 −1.0 −1.0 0.000 −1.0 0.000 −1.0 −0.5 0.0 0.5 1.0 −1.0 −0.5 0.0 0.5 1.0 −1.0 −0.5 0.0 0.5 1.0 x x x

Fig. 9: Inference results of trained PINN, FNN-TE-QPINN, and QNN-TE-QPINN Models for the two-dimensional Heat equation. (a), (b), and (c) The predicted solution, L2 relative error, and L-infinity relative error of the PINN model. (d), (e), and (f) The predicted solution, L2 relative error, and L-infinity relative error of the FNN-TE-QPINN model. (g), (h), and (i) The predicted solution, L2 relative error, and L-infinity relative error of the QNN-TE-QPINN model.

work, yields the best results. These better results underscore circuits—does not yet yield optimal results. This result that enhancing the embedding process significantly empowunderscores the critical role of classical models in scenarers quantum models to achieve stronger learning capabilities ios where data processing still requires efficient transitions and outperform classical counterparts. However, adopting a between classical data and quantum states. As quantum purely quantum approach for the entire embedding stage, as computing remains in the noisy intermediate-scale quantum in QNN-TE-QPINN, remains less feasible at present, as its era, where noise continues to degrade quantum properties, performance does not yet surpass that of the classical PINN. this interface remains a significant challenge that researchers must continue to address. IV. C ONCLUSIONS

Our future research will continue to focus on addressing Solving partial differential equations using machine learnthe embedding problem using both classical and quantum ing methods has demonstrated significant potential and remachine learning methods. The application of classical mains one of the most compelling research directions in the machine learning and deep learning architectures to the field. In this study, we leveraged the architectural advantages optimization of quantum systems is a promising research of quantum machine learning, combined with the proven direction that could yield breakthrough results in the near robustness of classical neural networks, to solve both onefuture. We hope that this study contributes a foundational and two-dimensional Heat equations. Our results indicate step toward this exciting and high-potential field. that hybrid quantum-classical models achieve high accuracy in solving the Heat equation. Furthermore, this research R EFERENCES

paves the way for practical applications of these models in

- O. Kyriienko, A. E. Paine, and V. E. Elfving, “Solving nonlinear

solving other types of complex nonlinear partial differential differential equations with differentiable quantum circuits,” Physical

equations in the future. Review A , vol. 103, no. 5, p. 052416, 2021.

However, this research also highlights that implementing

- N. B. Dehaghani, B. Tran, A. P. Aguiar, R. Wisniewski, and S. Mengel, “Quantum-assisted learning of time-dependent parabolic pdes,” in 2025

a purely quantum architecture—where both the embedding

### IEEE International Conference on Quantum Computing and Engineer-

and the primary learning circuit rely solely on quantum ing (QCE) , vol. 2. IEEE, 2025, pp. 598–599.

- B. Q. Tran, N. B. Dehaghani, A. P. Aguiar, R. Wisniewski, and S. Mengel, “A trainable-embedding quantum physics-informed framework for [multi-species](https://arxiv.org/abs/2602.09291) [reaction-diffusion](https://arxiv.org/abs/2602.09291) systems,” 2026. [Online]. Available: [https://arxiv.org/abs/2602.09291](https://arxiv.org/abs/2602.09291) [4] N. B. Dehaghani, A. P. Aguiar, and R. Wisniewski, “A hybrid quantumclassical physics-informed neural network architecture for solving quantum optimal control problems,” in 2024 IEEE International Conference on Quantum Computing and Engineering (QCE) , vol. 1. IEEE, 2024, pp. 1378–1386. [5] S. Berger, N. Hosters, and M. M¨ oller, “Trainable embedding quantum physics informed neural networks for solving nonlinear pdes,” Scientific Reports , vol. 15, no. 1, p. 18823, 2025. [6] A. Paszke, S. Gross, F. Massa, A. Lerer, J. Bradbury, G. Chanan, T. Killeen, Z. Lin, N. Gimelshein, L. Antiga, and Others, “PyTorch,” [http://pytorch.org,](http://pytorch.org,) 2019, accessed in 2026. [7] V. Bergholm, J. Izaac, M. Schuld, C. Gogolin et al. , “PennyLane: Automatic differentiation of hybrid quantum-classical computations,” [arXiv](https://arxiv.org/abs/1811.04968) [preprint](https://arxiv.org/abs/1811.04968) [arXiv:1811.04968](https://arxiv.org/abs/1811.04968) , 2018. [Online]. Available: https: //arxiv.org/abs/1811.04968 [8] REPACSS, “REPACSS: High Performance Computing Center,” https: //www.repacss.org/, accessed in 2026.