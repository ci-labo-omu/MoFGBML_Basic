# MoFGBML_Basic
**本リポジトリについて**

AIが金融や医療診断といった高リスクの意思決定に利用される際，AIの信頼性を保証するために透明性が求められます．特に，本質的に解釈可能なモデルは，内部機構が人間に理解可能なため，説明責任が求められる分野において有用です．ファジィシステムは，現実世界の不確実性を考慮した柔軟な意思決定を可能にする代表的な本質的に解釈可能なモデルです．多目的ファジィ遺伝的機械学習（Multi-objective Fuzzy Genetics-Based Machine Learning: MoFGBML）は，進化型多目的最適化アルゴリズムを用いることで，複数の目的間のトレードオフを考慮した多数のファジィ識別器を生成します．本リポジトリでは，精度と解釈可能性を同時に最適化するMoFGBMLを実行することができます．精度と公平性を同時に最適化するMoFGBMLについては，以下のリポジトリを利用してください．

# https://github.com/TakeruKonishi/MoFGBML_Fairness

**依存関係について**  

jMetal等のライブラリを使用しているため，ソースコードだけでは，依存関係でエラーが起こる可能性があります．ビルドツールにMavenを使うことで，依存関係のエラーを解決しています．


**簡単な使い方** 

本リポジトリはMavenプロジェクトになっているので，EclipseなどのIDEを使って開いてください．pom.xmlに依存関係を定義しているので，Eclipseであれば，pom.xmlを右クリック → 実行 → 3 Maven installを実行することで，依存関係のエラーが解決できます．


**実行可能JARファイルの生成**

pom.xml のあるフォルダで mvn clean package を実行してください（Maven と JDK が必要です）．Eclipse では pom.xmlを右クリック → 実行 → Maven build のゴールに clean package を指定します．エントリーポイントは cilabo.main.impl.basic.MoFGBML_Basic_Main に設定済みです．

生成物は target/MoFGBML-23.0.0-SNAPSHOT-Basic.jar と target/dependency/ です．実行時には JAR と同じフォルダに dependency/ を置いてください．


**その他**  

適宜データセットを追加，constsを変更して使用してください．

# MoFGBML_Basic
**About this repository**

When AI is used for high-risk decisions such as finance and medical diagnosis, transparency is required to ensure its reliability. In particular, inherently interpretable models are useful where accountability is demanded, as their internal mechanisms are understandable to humans. Fuzzy systems are representative inherently interpretable models that can make flexible decisions considering real-world uncertainties. Multi-objective Fuzzy Genetics-Based Machine Learning (MoFGBML) generates a number of fuzzy classifiers considering trade-offs among multiple objectives by using an evolutionary multi-objective optimization algorithm. Using this repository, you can perform MoFGBML that simultaneously optimizes accuracy and interpretability. For MoFGBML that simultaneously optimizes accuracy and fairness, please use the following repository.

# https://github.com/TakeruKonishi/MoFGBML_Fairness

**About dependencies**

Since this repository uses libraries such as jMetal, dependency errors may occur when using the source code alone. Maven is used as a build tool to manage dependencies and resolve these errors.


**Simple usage**  

This repository is organized as a Maven project. Please open it using an IDE such as Eclipse. Since the dependencies are defined in pom.xml, Eclipse users can resolve dependency errors by selecting Right-click pom.xml → Run As → 3 Maven install.


**Generation of executable JAR file**  

Run mvn clean package in the directory containing pom.xml (Maven and a JDK are required). In Eclipse, right-click pom.xml, select Run As → Maven build, and specify clean package as the build goals. The entry point is already configured as cilabo.main.impl.basic.MoFGBML_Basic_Main.

The generated outputs are target/MoFGBML-23.0.0-SNAPSHOT-Basic.jar and target/dependency/. When running the JAR file, ensure that the dependency/ directory is located in the same directory as the JAR file.


**Other**  

Please add datasets and change consts as necessary.
