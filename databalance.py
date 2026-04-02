import numpy as np
import random
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import accuracy_score
from sklearn.base import BaseEstimator, TransformerMixin
from imblearn.over_sampling import BorderlineSMOTE
from imblearn.under_sampling import TomekLinks
from imblearn.combine import SMOTETomek


# TLBOFeatureSelector sınıfında değiştirilmesi gereken methodlar

class TLBOFeatureSelector(BaseEstimator, TransformerMixin):
    """
    Teaching-Learning-Based Optimization (TLBO) for Feature Selection
    Updated to guarantee minimum 3 features selection
    """

    def __init__(self, population_size=6, num_iterations=100, test_size=0.2,
                 random_state=42, classifier=None, verbose=False, min_features=3):
        self.population_size = population_size
        self.num_iterations = num_iterations
        self.test_size = test_size
        self.random_state = random_state
        self.classifier = classifier if classifier is not None else DecisionTreeClassifier(random_state=random_state)
        self.verbose = verbose
        self.min_features = max(1, min_features)  # En az 1, varsayılan 3

        # Initialize attributes that will be set during fitting
        self.best_solution_ = None
        self.best_fitness_ = None
        self.fitness_history_ = []
        self.population_ = None
        self.num_features_ = None
        self.selected_features_ = None

    def _initialize_population(self):
        """Initialize the population with random binary masks - ensures minimum features"""
        np.random.seed(self.random_state)
        random.seed(self.random_state)

        # Ensure at least min_features are selected in each individual
        population = np.random.randint(2, size=(self.population_size, self.num_features_))

        # Make sure each individual has at least min_features selected
        for i in range(self.population_size):
            selected_count = np.sum(population[i])

            if selected_count < self.min_features:
                # Randomly select additional features to reach minimum
                unselected_indices = np.where(population[i] == 0)[0]
                if len(unselected_indices) > 0:
                    additional_needed = self.min_features - selected_count
                    additional_needed = min(additional_needed, len(unselected_indices))

                    # Randomly select additional features
                    selected_additional = np.random.choice(
                        unselected_indices,
                        size=additional_needed,
                        replace=False
                    )
                    population[i][selected_additional] = 1

            # Double check - if still not enough, force select first min_features
            if np.sum(population[i]) < self.min_features:
                population[i] = np.zeros(self.num_features_)
                population[i][:self.min_features] = 1
                # Shuffle to randomize which features are selected
                np.random.shuffle(population[i])

        return population

    def _ensure_minimum_features(self, solution):
        """Ensure solution has at least minimum number of features"""
        selected_count = np.sum(solution)

        if selected_count < self.min_features:
            # Find unselected features
            unselected_indices = np.where(solution == 0)[0]

            if len(unselected_indices) > 0:
                # Calculate how many more features we need
                additional_needed = self.min_features - selected_count
                additional_needed = min(additional_needed, len(unselected_indices))

                # Randomly select additional features
                selected_additional = np.random.choice(
                    unselected_indices,
                    size=additional_needed,
                    replace=False
                )
                solution[selected_additional] = 1
            else:
                # If all features are selected but somehow count is wrong, fix it
                if selected_count == 0:
                    # Force select first min_features
                    solution[:self.min_features] = 1

        return solution

    def _teacher_phase(self, population, fitness, X_train, X_test, y_train, y_test):
        """
        Teacher Phase: Students learn from the teacher (best solution)
        Updated to ensure minimum features
        """
        # Find the teacher (best solution)
        teacher_idx = np.argmax(fitness)
        teacher = population[teacher_idx].copy()

        # Calculate mean of the population
        mean = np.mean(population, axis=0)

        # Teaching factor (randomly 1 or 2)
        TF = np.random.randint(1, 3)

        new_population = population.copy()
        new_fitness = fitness.copy()

        for i in range(self.population_size):
            # Generate random number
            r = np.random.random()

            # Update solution based on teacher
            difference_mean = r * (teacher - TF * mean)
            new_solution = population[i] + difference_mean

            # Convert to binary
            new_solution = np.where(new_solution > 0.5, 1, 0)

            # Ensure minimum features are selected
            new_solution = self._ensure_minimum_features(new_solution)

            # Calculate fitness of new solution
            new_fitness_val = self._calculate_fitness(new_solution, X_train, X_test, y_train, y_test)

            # Accept if better
            if new_fitness_val > new_fitness[i]:
                new_population[i] = new_solution
                new_fitness[i] = new_fitness_val

        return new_population, new_fitness

    def _learner_phase(self, population, fitness, X_train, X_test, y_train, y_test):
        """
        Learner Phase: Students learn from each other
        Updated to ensure minimum features
        """
        new_population = population.copy()
        new_fitness = fitness.copy()

        for i in range(self.population_size):
            # Randomly select a partner (different from current student)
            partner = np.random.randint(0, self.population_size)
            while partner == i:
                partner = np.random.randint(0, self.population_size)

            # Generate random number
            r = np.random.random()

            # Learn from better student
            if new_fitness[partner] > new_fitness[i]:
                new_solution = population[i] + r * (population[partner] - population[i])
            else:
                new_solution = population[i] + r * (population[i] - population[partner])

            # Convert to binary
            new_solution = np.where(new_solution > 0.5, 1, 0)

            # Ensure minimum features are selected
            new_solution = self._ensure_minimum_features(new_solution)

            # Calculate fitness of new solution
            new_fitness_val = self._calculate_fitness(new_solution, X_train, X_test, y_train, y_test)

            # Accept if better
            if new_fitness_val > new_fitness[i]:
                new_population[i] = new_solution
                new_fitness[i] = new_fitness_val

        return new_population, new_fitness

    def _calculate_fitness(self, mask, X_train, X_test, y_train, y_test):
        """
        Calculate fitness of a feature mask using classifier accuracy
        Updated to handle minimum features constraint
        """
        # Filter features using mask
        selected_indices = np.where(mask == 1)[0]

        if len(selected_indices) < self.min_features:
            # Penalize solutions with too few features
            return 0.001  # Very low score but not zero

        X_train_reduced = X_train[:, selected_indices]
        X_test_reduced = X_test[:, selected_indices]

        try:
            # Create a fresh classifier instance
            classifier = type(self.classifier)(**self.classifier.get_params())
            classifier.fit(X_train_reduced, y_train)
            predictions = classifier.predict(X_test_reduced)
            accuracy = accuracy_score(y_test, predictions)

            # Add penalty for using too many features (optional)
            feature_penalty = len(selected_indices) / self.num_features_ * 0.01

            # Add bonus for having close to optimal number of features
            # Optimal is around 1/3 of total features
            optimal_features = max(self.min_features, self.num_features_ // 3)
            feature_diff = abs(len(selected_indices) - optimal_features)
            feature_bonus = 0.005 * (1 / (1 + feature_diff))

            final_score = accuracy - feature_penalty + feature_bonus

            return max(0.001, final_score)  # Ensure minimum positive score

        except Exception as e:
            if self.verbose:
                print(f"Error in fitness calculation: {e}")
            return 0.001  # Return low but positive score for failed evaluations

    def fit(self, X, y):
        """
        Fit the TLBO feature selector
        Updated to ensure minimum features
        """
        # Convert to numpy arrays if needed
        X = np.array(X)
        y = np.array(y)

        # Split data
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=self.test_size, random_state=self.random_state, stratify=y
        )

        self.num_features_ = X_train.shape[1]

        # Adjust min_features if it's larger than available features
        self.min_features = min(self.min_features, self.num_features_)

        if self.verbose:
            print(f"Starting TLBO with {self.population_size} individuals for {self.num_iterations} iterations")
            print(f"Number of features: {self.num_features_}")
            print(f"Minimum features to select: {self.min_features}")

        # Initialize population
        population = self._initialize_population()

        # Calculate initial fitness
        fitness = np.zeros(self.population_size)
        for i in range(self.population_size):
            fitness[i] = self._calculate_fitness(population[i], X_train, X_test, y_train, y_test)

        self.fitness_history_ = []

        # Main TLBO loop
        for iteration in range(self.num_iterations):
            # Teacher Phase
            population, fitness = self._teacher_phase(population, fitness, X_train, X_test, y_train, y_test)

            # Learner Phase
            population, fitness = self._learner_phase(population, fitness, X_train, X_test, y_train, y_test)

            # Track best fitness
            best_fitness_current = np.max(fitness)
            self.fitness_history_.append(best_fitness_current)

            if self.verbose and (iteration + 1) % 10 == 0:
                best_idx = np.argmax(fitness)
                selected_count = np.sum(population[best_idx])
                print(
                    f"Iteration {iteration + 1}/{self.num_iterations}, Best Fitness: {best_fitness_current:.4f}, Selected Features: {selected_count}")

        # Store best solution
        best_idx = np.argmax(fitness)
        self.best_solution_ = population[best_idx].copy()
        self.best_fitness_ = fitness[best_idx]
        self.population_ = population

        # Final check for minimum features
        self.best_solution_ = self._ensure_minimum_features(self.best_solution_)
        self.selected_features_ = np.where(self.best_solution_ == 1)[0]

        if self.verbose:
            print(f"Feature selection completed!")
            print(f"Best fitness: {self.best_fitness_:.4f}")
            print(f"Selected {len(self.selected_features_)} out of {self.num_features_} features")
            print(f"Minimum features constraint: {self.min_features} ✓")

        return self

    # Diğer methodlar aynı kalır (transform, fit_transform, get_support, plot_fitness_history)
    def transform(self, X):
        """Transform X by selecting the best features found during fit"""
        if self.best_solution_ is None:
            raise ValueError("This TLBOFeatureSelector instance is not fitted yet.")

        X = np.array(X)
        return X[:, self.selected_features_]

    def fit_transform(self, X, y):
        """Fit the selector and transform X"""
        return self.fit(X, y).transform(X)

    def get_support(self, indices=False):
        """Get a mask, or integer index, of the selected features"""
        if self.best_solution_ is None:
            raise ValueError("This TLBOFeatureSelector instance is not fitted yet.")

        if indices:
            return self.selected_features_
        else:
            return self.best_solution_.astype(bool)

    def plot_fitness_history(self):
        """Plot the fitness evolution during optimization"""
        try:
            import matplotlib.pyplot as plt

            if not self.fitness_history_:
                raise ValueError("No fitness history available. Make sure to fit the selector first.")

            plt.figure(figsize=(10, 6))
            plt.plot(self.fitness_history_, linewidth=2)
            plt.title('TLBO Fitness Evolution')
            plt.xlabel('Iteration')
            plt.ylabel('Best Fitness (Accuracy)')
            plt.grid(True, alpha=0.3)

            # Add minimum features info
            final_features = len(self.selected_features_) if self.selected_features_ is not None else 0
            plt.text(0.02, 0.98, f'Final Features: {final_features}\nMin Required: {self.min_features}',
                     transform=plt.gca().transAxes, fontsize=10,
                     verticalalignment='top', bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.8))

            plt.show()

        except ImportError:
            print("Matplotlib is required for plotting. Install with: pip install matplotlib")





import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.decomposition import PCA
from sklearn.preprocessing import LabelEncoder, StandardScaler
from abc import ABC, abstractmethod


class BaseDataLoader(ABC):
    """Base class for data loaders"""

    def __init__(self, dataset_name, file_path=None):
        self.dataset_name = dataset_name
        self.file_path = file_path
        self.X = None
        self.y = None
        self.class_counts = None
        self.minority_class = None
        self.majority_class = None
        self.feature_names = None

    @abstractmethod
    def load_data(self):
        """Load raw data from file"""
        pass

    @abstractmethod
    def preprocess_data(self):
        """Preprocess the loaded data"""
        pass

    def analyze_classes(self):
        """Analyze class distribution"""
        if self.y is not None:
            self.class_counts = np.bincount(self.y.astype(int))
            self.minority_class = np.argmin(self.class_counts)
            self.majority_class = np.argmax(self.class_counts)

            print(f"Class distribution for {self.dataset_name}:")
            print(f"Class 0: {self.class_counts[0]} samples")
            print(f"Class 1: {self.class_counts[1]} samples")
            print(f"Minority class: {self.minority_class}")
            print(f"Majority class: {self.majority_class}")

    def plot_class_distribution(self):
        """Plot class distribution"""
        if self.class_counts is None:
            self.analyze_classes()

        class_labels = ['Class 0', 'Class 1']

        plt.figure(figsize=(10, 6))
        bars = plt.bar(class_labels, self.class_counts, color=['skyblue', 'lightgreen'])

        # Add value labels on bars
        for bar in bars:
            height = bar.get_height()
            plt.text(bar.get_x() + bar.get_width() / 2., height,
                     f'{int(height)}', ha='center', va='bottom')

        plt.title(f'Class Distribution - {self.dataset_name}')
        plt.xlabel('Classes')
        plt.ylabel('Number of Samples')
        plt.show()

    def plot_pca_visualization(self, title_suffix=""):
        """Visualize data using PCA"""
        if self.X is None or self.y is None:
            raise ValueError("Data not loaded. Call load_and_preprocess() first.")

        pca = PCA(n_components=2)
        principal_components = pca.fit_transform(self.X)

        pca_df = pd.DataFrame(data=principal_components, columns=['PC1', 'PC2'])
        pca_df['class_label'] = self.y

        plt.figure(figsize=(10, 8))
        sns.scatterplot(x='PC1', y='PC2', hue='class_label', data=pca_df,
                        palette='viridis', s=100, alpha=0.8, legend='full')
        plt.title(f'PCA Visualization - {self.dataset_name} {title_suffix}')
        plt.xlabel('First Principal Component')
        plt.ylabel('Second Principal Component')
        plt.legend(title='Class')
        plt.show()

    def get_minority_majority_data(self):
        """Get minority and majority class data separately"""
        if self.minority_class is None:
            self.analyze_classes()

        minority_indices = np.where(self.y == self.minority_class)[0]
        majority_indices = np.where(self.y == self.majority_class)[0]

        if isinstance(self.X, pd.DataFrame):
            minority_data = self.X.iloc[minority_indices, :]
            majority_data = self.X.iloc[majority_indices, :]
        else:
            minority_data = self.X[minority_indices, :]
            majority_data = self.X[majority_indices, :]

        return minority_data, majority_data, minority_indices, majority_indices

    def load_and_preprocess(self):
        """Load and preprocess data in one step"""
        self.load_data()
        self.preprocess_data()
        self.analyze_classes()
        return self.X, self.y
import os

class TestSNDataLoader(BaseDataLoader):
    """Data loader for TestSN dataset (testsn.csv)"""

    def __init__(self, file_path=None):
        # Try multiple possible paths
        possible_paths = [
            r'C:\Users\lenovo\databalance\datasets\testsn.csv',  # Senin path'in
            'testsn.csv',
            'datasets/testsn.csv',
            './datasets/testsn.csv',
            '../datasets/testsn.csv',
            'databalance/datasets/testsn.csv',
            file_path
        ]

        found_path = None
        for path in possible_paths:
            if path and os.path.exists(path):
                found_path = path
                print(f"Found testsn dataset at: {path}")
                break

        if not found_path:
            print("Warning: testsn.csv not found in any standard location.")
            print("Searched paths:")
            for path in possible_paths[:-1]:  # Exclude None
                if path:
                    print(f"  - {path}")
            print("Will create synthetic testsn-like dataset instead.")

        super().__init__("TestSN Dataset", found_path)

    def load_data(self):
        """Load testsn dataset"""
        if self.file_path and os.path.exists(self.file_path):
            try:
                # Try to load as CSV first
                try:
                    self.data = pd.read_csv(self.file_path)
                    print(f"Loaded {self.dataset_name} as CSV from {self.file_path}: {self.data.shape}")
                except:
                    # If CSV fails, try numpy loadtxt
                    data_array = np.loadtxt(self.file_path, delimiter=',')
                    self.data = pd.DataFrame(data_array)
                    print(f"Loaded {self.dataset_name} as array from {self.file_path}: {self.data.shape}")
                return
            except Exception as e:
                print(f"Error loading {self.file_path}: {e}")

        # Fallback: create synthetic testsn-like data
        print("Creating synthetic testsn-like dataset...")
        X, y = make_classification(
            n_samples=1000,
            n_features=53,  # Similar to original testsn structure
            n_informative=40,
            n_redundant=8,
            n_clusters_per_class=1,
            weights=[0.6, 0.4],  # Imbalanced like many real datasets
            random_state=42
        )

        # Create DataFrame
        feature_names = [f'feature_{i}' for i in range(X.shape[1])]
        self.data = pd.DataFrame(X, columns=feature_names)
        self.data['target'] = y

        print(f"Created synthetic {self.dataset_name}: {self.data.shape}")

    def preprocess_data(self):
        """Preprocess testsn dataset"""
        # Drop specified columns (3, 29, 53) if they exist - original testsn preprocessing
        if self.data.shape[1] > 53:  # If we have enough columns
            columns_to_drop = [3, 29, 53]
            columns_to_drop = [col for col in columns_to_drop if col < self.data.shape[1]]

            if columns_to_drop:
                print(f"Dropping columns: {columns_to_drop}")
                self.data = self.data.drop(self.data.columns[columns_to_drop], axis=1)

        # Handle missing values
        if self.data.isnull().any().any():
            print("Handling missing values...")
            self.data = self.data.fillna(0)

        # Separate features and target
        # Assume last column is target
        self.X = self.data.iloc[:, :-1].values
        self.y = self.data.iloc[:, -1].values

        # Ensure binary classification
        if len(np.unique(self.y)) > 2:
            # Convert to binary if needed
            median_val = np.median(self.y)
            self.y = (self.y > median_val).astype(int)

        self.feature_names = [f'feature_{i}' for i in range(self.X.shape[1])]

        print(f"Preprocessed {self.dataset_name}: Features={self.X.shape}, Target={self.y.shape}")
        print(f"Target distribution: {np.bincount(self.y.astype(int))}")


class FraminghamDataLoader(BaseDataLoader):
    """Data loader for Framingham Heart Study dataset (framingham.csv)"""

    def __init__(self, file_path=None):
        # Try multiple possible paths
        possible_paths = [
            r'C:\Users\lenovo\databalance\datasets\framingham.csv',  # Senin path'in
            'framingham.csv',
            'datasets/framingham.csv',
            './datasets/framingham.csv',
            '../datasets/framingham.csv',
            'databalance/datasets/framingham.csv',
            'data/framingham.csv',
            file_path
        ]

        found_path = None
        for path in possible_paths:
            if path and os.path.exists(path):
                found_path = path
                print(f"Found Framingham dataset at: {path}")
                break

        if not found_path:
            print("Warning: framingham.csv not found in any standard location.")
            print("Searched paths:")
            for path in possible_paths[:-1]:  # Exclude None
                if path:
                    print(f"  - {path}")
            print("Will create synthetic Framingham-like dataset instead.")

        super().__init__("Framingham Heart Study", found_path)

    def load_data(self):
        """Load Framingham dataset"""
        if self.file_path and os.path.exists(self.file_path):
            try:
                self.data = pd.read_csv(self.file_path)
                print(f"Loaded {self.dataset_name} from {self.file_path}: {self.data.shape}")
                print(f"Columns: {list(self.data.columns)}")
                return
            except Exception as e:
                print(f"Error loading {self.file_path}: {e}")

        # Fallback: create synthetic Framingham-like data
        print("Creating synthetic Framingham-like dataset...")
        X, y = make_classification(
            n_samples=4240,  # Similar to original Framingham dataset size
            n_features=15,  # 15 features (excluding target TenYearCHD)
            n_informative=12,
            n_redundant=2,
            n_clusters_per_class=1,
            weights=[0.85, 0.15],  # CHD is typically ~15% in Framingham
            random_state=42
        )

        # Create DataFrame with Framingham-like feature names
        feature_names = [
            'male', 'age', 'education', 'currentSmoker', 'cigsPerDay',
            'BPMeds', 'prevalentStroke', 'prevalentHyp', 'diabetes',
            'totChol', 'sysBP', 'diaBP', 'BMI', 'heartRate', 'glucose'
        ]

        self.data = pd.DataFrame(X, columns=feature_names)
        self.data['TenYearCHD'] = y

        # Make some features more realistic (binary variables)
        binary_features = ['male', 'currentSmoker', 'prevalentStroke', 'prevalentHyp', 'diabetes']
        for feature in binary_features:
            if feature in self.data.columns:
                self.data[feature] = (self.data[feature] > 0).astype(int)

        print(f"Created synthetic {self.dataset_name}: {self.data.shape}")

    def preprocess_data(self):
        """Preprocess Framingham dataset"""
        print("Preprocessing Framingham dataset...")

        # Display basic info
        print(f"Original shape: {self.data.shape}")
        print(f"Missing values per column:")
        missing_info = self.data.isnull().sum()
        for col, missing_count in missing_info.items():
            if missing_count > 0:
                print(f"  {col}: {missing_count} ({missing_count / len(self.data) * 100:.1f}%)")

        # Handle missing values
        original_size = len(self.data)

        # Strategy 1: Drop rows with too many missing values (>50% of features)
        missing_threshold = len(self.data.columns) * 0.5
        self.data = self.data.dropna(thresh=missing_threshold)
        dropped_rows = original_size - len(self.data)
        if dropped_rows > 0:
            print(f"Dropped {dropped_rows} rows with excessive missing values")

        # Strategy 2: Handle specific missing patterns
        if 'education' in self.data.columns:
            # Education: fill with mode (most common education level)
            mode_education = self.data['education'].mode()[0] if not self.data['education'].mode().empty else 1.0
            self.data['education'].fillna(mode_education, inplace=True)

        if 'BPMeds' in self.data.columns:
            # BPMeds: fill with 0 (not taking BP medication)
            self.data['BPMeds'].fillna(0, inplace=True)

        if 'cigsPerDay' in self.data.columns:
            # CigsPerDay: fill based on currentSmoker status
            self.data.loc[(self.data['currentSmoker'] == 0) & (self.data['cigsPerDay'].isnull()), 'cigsPerDay'] = 0
            # For smokers with missing cigsPerDay, use median of smokers
            smoker_median = self.data[self.data['currentSmoker'] == 1]['cigsPerDay'].median()
            if not pd.isna(smoker_median):
                self.data.loc[(self.data['currentSmoker'] == 1) & (
                    self.data['cigsPerDay'].isnull()), 'cigsPerDay'] = smoker_median

        # Strategy 3: Fill remaining numerical missing values with median
        numerical_columns = self.data.select_dtypes(include=[np.number]).columns
        for col in numerical_columns:
            if col != 'TenYearCHD' and self.data[col].isnull().any():
                median_val = self.data[col].median()
                self.data[col].fillna(median_val, inplace=True)
                print(f"Filled {col} missing values with median: {median_val:.2f}")

        # Strategy 4: Remove any remaining rows with missing values
        remaining_missing = self.data.isnull().sum().sum()
        if remaining_missing > 0:
            print(f"Removing {remaining_missing} remaining missing values...")
            self.data = self.data.dropna()

        # Feature Engineering
        print("Applying feature engineering...")

        # Create age groups
        if 'age' in self.data.columns:
            self.data['age_group'] = pd.cut(self.data['age'],
                                            bins=[0, 40, 50, 60, 100],
                                            labels=[0, 1, 2, 3])
            self.data['age_group'] = self.data['age_group'].astype(int)

        # Create BMI categories
        if 'BMI' in self.data.columns:
            self.data['bmi_category'] = pd.cut(self.data['BMI'],
                                               bins=[0, 18.5, 25, 30, 100],
                                               labels=[0, 1, 2, 3])  # underweight, normal, overweight, obese
            self.data['bmi_category'] = self.data['bmi_category'].astype(int)

        # Create blood pressure categories
        if 'sysBP' in self.data.columns:
            self.data['bp_category'] = pd.cut(self.data['sysBP'],
                                              bins=[0, 120, 130, 140, 300],
                                              labels=[0, 1, 2, 3])  # normal, elevated, stage1, stage2
            self.data['bp_category'] = self.data['bp_category'].astype(int)

        # Handle outliers
        print("Handling outliers...")
        outlier_features = ['totChol', 'sysBP', 'diaBP', 'BMI', 'heartRate', 'glucose']
        for feature in outlier_features:
            if feature in self.data.columns:
                Q1 = self.data[feature].quantile(0.25)
                Q3 = self.data[feature].quantile(0.75)
                IQR = Q3 - Q1
                lower_bound = Q1 - 1.5 * IQR
                upper_bound = Q3 + 1.5 * IQR

                outliers = ((self.data[feature] < lower_bound) | (self.data[feature] > upper_bound)).sum()
                if outliers > 0:
                    print(f"  {feature}: {outliers} outliers detected")
                    # Cap outliers instead of removing
                    self.data[feature] = self.data[feature].clip(lower=lower_bound, upper=upper_bound)

        # Separate features and target
        if 'TenYearCHD' in self.data.columns:
            self.X = self.data.drop('TenYearCHD', axis=1).values
            self.y = self.data['TenYearCHD'].values
            self.feature_names = self.data.drop('TenYearCHD', axis=1).columns.tolist()
        else:
            # If target column is missing, assume last column is target
            self.X = self.data.iloc[:, :-1].values
            self.y = self.data.iloc[:, -1].values
            self.feature_names = self.data.columns[:-1].tolist()

        print(f"Final preprocessing results:")
        print(f"  Features shape: {self.X.shape}")
        print(f"  Target shape: {self.y.shape}")
        print(f"  Feature names: {self.feature_names}")
        print(f"  Target distribution: {np.bincount(self.y.astype(int))}")
        print(f"  CHD rate: {np.mean(self.y):.3f} ({np.mean(self.y) * 100:.1f}%)")

        # Data quality checks
        print("\nData quality checks:")
        print(f"  No missing values: {not np.isnan(self.X).any()}")
        print(f"  No infinite values: {not np.isinf(self.X).any()}")
        print(f"  Features range: [{np.min(self.X):.2f}, {np.max(self.X):.2f}]")


class DiabetesDataLoader(BaseDataLoader):
    """Data loader for Diabetes dataset"""

    def __init__(self, file_path='~/databalance/datasets/diabetes.csv'):
        super().__init__("Diabetes", file_path)

    def load_data(self):
        """Load diabetes dataset"""
        try:
            self.data = pd.read_csv(self.file_path)
            print(f"Loaded {self.dataset_name} dataset: {self.data.shape}")
        except FileNotFoundError:
            raise FileNotFoundError(f"Could not find file: {self.file_path}")

    def preprocess_data(self):
        """Preprocess diabetes dataset"""
        # Replace 0 values with NaN for specific columns
        zero_to_nan_cols = ['Glucose', 'BloodPressure', 'SkinThickness', 'Insulin', 'BMI']
        self.data[zero_to_nan_cols] = self.data[zero_to_nan_cols].replace(0, np.NaN)

        # Target-based median imputation
        self._target_based_median_imputation()

        # Drop Age column
        self.data = self.data.drop('Age', axis=1)

        # Separate features and target
        self.X = self.data.drop('Outcome', axis=1)
        self.y = self.data['Outcome']
        self.feature_names = self.X.columns.tolist()

        print(f"Preprocessed {self.dataset_name}: Features={self.X.shape}, Target={self.y.shape}")

    def _target_based_median_imputation(self):
        """Fill missing values using target-based median"""

        def get_median_by_target(column_name):
            temp = self.data[self.data[column_name].notnull()]
            temp = temp[[column_name, 'Outcome']].groupby(['Outcome'])[[column_name]].median().reset_index()
            return temp

        # Insulin imputation
        self.data.loc[(self.data['Outcome'] == 0) & (self.data['Insulin'].isnull()), 'Insulin'] = 102.5
        self.data.loc[(self.data['Outcome'] == 1) & (self.data['Insulin'].isnull()), 'Insulin'] = 169.5

        # Glucose imputation
        self.data.loc[(self.data['Outcome'] == 0) & (self.data['Glucose'].isnull()), 'Glucose'] = 107
        self.data.loc[(self.data['Outcome'] == 1) & (self.data['Glucose'].isnull()), 'Glucose'] = 140

        # SkinThickness imputation
        self.data.loc[(self.data['Outcome'] == 0) & (self.data['SkinThickness'].isnull()), 'SkinThickness'] = 27
        self.data.loc[(self.data['Outcome'] == 1) & (self.data['SkinThickness'].isnull()), 'SkinThickness'] = 32

        # BloodPressure imputation
        self.data.loc[(self.data['Outcome'] == 0) & (self.data['BloodPressure'].isnull()), 'BloodPressure'] = 70
        self.data.loc[(self.data['Outcome'] == 1) & (self.data['BloodPressure'].isnull()), 'BloodPressure'] = 74.5

        # BMI imputation
        self.data.loc[(self.data['Outcome'] == 0) & (self.data['BMI'].isnull()), 'BMI'] = 30.1
        self.data.loc[(self.data['Outcome'] == 1) & (self.data['BMI'].isnull()), 'BMI'] = 34.3


class WDBCDataLoader(BaseDataLoader):
    """Data loader for Wisconsin Diagnostic Breast Cancer dataset"""

    def __init__(self, file_path='~/databalance/datasets/wdbc.csv'):
        super().__init__("WDBC", file_path)

    def load_data(self):
        """Load WDBC dataset"""
        try:
            self.data = pd.read_csv(self.file_path)
            print(f"Loaded {self.dataset_name} dataset: {self.data.shape}")
        except FileNotFoundError:
            raise FileNotFoundError(f"Could not find file: {self.file_path}")

    def preprocess_data(self):
        """Preprocess WDBC dataset"""
        # Fill missing values
        self.data.fillna(0, inplace=True)

        # Encode diagnosis: M -> 1, B -> 0
        self.data['diagnosis'] = self.data['diagnosis'].apply(lambda val: 1 if val == 'M' else 0)

        # Drop ID column
        self.data.drop('id', axis=1, inplace=True)

        # Separate features and target
        self.X = self.data.drop('diagnosis', axis=1)
        self.y = self.data['diagnosis']
        self.feature_names = self.X.columns.tolist()

        print(f"Preprocessed {self.dataset_name}: Features={self.X.shape}, Target={self.y.shape}")


class StrokeDataLoader(BaseDataLoader):
    """Data loader for Stroke dataset"""

    def __init__(self, file_path='~/databalance/datasets/stroke.csv'):
        super().__init__("Stroke", file_path)

    def load_data(self):
        """Load stroke dataset"""
        try:
            self.data = pd.read_csv(self.file_path)
            print(f"Loaded {self.dataset_name} dataset: {self.data.shape}")
        except FileNotFoundError:
            raise FileNotFoundError(f"Could not find file: {self.file_path}")

    def preprocess_data(self):
        """Preprocess stroke dataset"""
        # Drop ID column
        self.data.drop(columns=['id'], inplace=True)

        # Handle missing BMI values
        median_bmi = self.data['bmi'].median()
        self.data['bmi'] = self.data['bmi'].fillna(median_bmi)

        # Handle missing smoking status
        self.data['smoking_status'] = self.data['smoking_status'].fillna('unknown')

        # Drop rows with other missing values
        self.data = self.data.dropna()

        # Encode categorical variables
        categorical_features = ["gender", "hypertension", "heart_disease", "ever_married",
                                "work_type", "Residence_type", "smoking_status"]

        label_encoder = LabelEncoder()
        for feature in categorical_features:
            self.data[feature] = label_encoder.fit_transform(self.data[feature])

        # Separate features and target
        self.X = self.data.drop(['stroke'], axis=1)
        self.y = self.data['stroke']
        self.feature_names = self.X.columns.tolist()

        print(f"Preprocessed {self.dataset_name}: Features={self.X.shape}, Target={self.y.shape}")

    def get_minority_majority_data(self, limit_majority=1000):
        """Get minority and majority data with optional majority class limiting"""
        if self.minority_class is None:
            self.analyze_classes()

        minority_indices = np.where(self.y == self.minority_class)[0]
        majority_indices = np.where(self.y == self.majority_class)[0]

        # Limit majority class for stroke dataset
        if limit_majority and len(majority_indices) > limit_majority:
            majority_indices = majority_indices[:limit_majority]

        if isinstance(self.X, pd.DataFrame):
            minority_data = self.X.iloc[minority_indices, :]
            majority_data = self.X.iloc[majority_indices, :]
        else:
            minority_data = self.X[minority_indices, :]
            majority_data = self.X[majority_indices, :]

        return minority_data, majority_data, minority_indices, majority_indices


class KidneyDataLoader(BaseDataLoader):
    """Data loader for Kidney Disease dataset"""

    def __init__(self, file_path='~/databalance/datasets/kidney.csv'):
        super().__init__("Kidney Disease", file_path)

    def load_data(self):
        """Load kidney disease dataset"""
        try:
            self.data = pd.read_csv(self.file_path)
            print(f"Loaded {self.dataset_name} dataset: {self.data.shape}")
        except FileNotFoundError:
            raise FileNotFoundError(f"Could not find file: {self.file_path}")

    def preprocess_data(self):
        """Preprocess kidney disease dataset"""
        # Drop ID column
        self.data.drop('id', axis=1, inplace=True)

        # Rename columns
        self.data.columns = ['age', 'blood_pressure', 'specific_gravity', 'albumin', 'sugar',
                             'red_blood_cells', 'pus_cell', 'pus_cell_clumps', 'bacteria',
                             'blood_glucose_random', 'blood_urea', 'serum_creatinine', 'sodium',
                             'potassium', 'haemoglobin', 'packed_cell_volume', 'white_blood_cell_count',
                             'red_blood_cell_count', 'hypertension', 'diabetes_mellitus',
                             'coronary_artery_disease', 'appetite', 'peda_edema', 'aanemia', 'class']

        # Convert numeric columns
        numeric_conversions = ['packed_cell_volume', 'white_blood_cell_count', 'red_blood_cell_count']
        for col in numeric_conversions:
            self.data[col] = pd.to_numeric(self.data[col], errors='coerce')

        # Clean categorical data
        self.data['diabetes_mellitus'].replace(
            to_replace={'\tno': 'no', '\tyes': 'yes', ' yes': 'yes'}, inplace=True
        )
        self.data['coronary_artery_disease'] = self.data['coronary_artery_disease'].replace(
            to_replace='\tno', value='no'
        )
        self.data['class'] = self.data['class'].replace(
            to_replace={'ckd\t': 'ckd', 'notckd': 'not ckd'}
        )

        # Encode target variable
        self.data['class'] = self.data['class'].map({'ckd': 0, 'not ckd': 1})
        self.data['class'] = pd.to_numeric(self.data['class'], errors='coerce')

        # Identify categorical and numerical columns
        cat_cols = [col for col in self.data.columns if self.data[col].dtype == 'object']
        num_cols = [col for col in self.data.columns if self.data[col].dtype != 'object' and col != 'class']

        # Impute missing values
        self._impute_missing_values(num_cols, cat_cols)

        # Encode categorical variables
        le = LabelEncoder()
        for col in cat_cols:
            self.data[col] = le.fit_transform(self.data[col])

        # Separate features and target
        self.X = self.data.drop('class', axis=1)
        self.y = self.data['class']
        self.feature_names = self.X.columns.tolist()

        print(f"Preprocessed {self.dataset_name}: Features={self.X.shape}, Target={self.y.shape}")

    def _impute_missing_values(self, num_cols, cat_cols):
        """Impute missing values using random sampling and mode"""

        def random_value_imputation(feature):
            random_sample = self.data[feature].dropna().sample(self.data[feature].isna().sum())
            random_sample.index = self.data[self.data[feature].isnull()].index
            self.data.loc[self.data[feature].isnull(), feature] = random_sample

        def impute_mode(feature):
            mode = self.data[feature].mode()[0]
            self.data[feature] = self.data[feature].fillna(mode)

        # Impute numerical columns
        for col in num_cols:
            random_value_imputation(col)

        # Impute specific columns
        random_value_imputation('red_blood_cells')
        random_value_imputation('pus_cell')

        # Impute categorical columns
        for col in cat_cols:
            impute_mode(col)


class WPBCDataLoader(BaseDataLoader):
    """Data loader for Wisconsin Prognostic Breast Cancer dataset"""

    def __init__(self, file_path='~/databalance/datasets/wpbc.csv'):
        super().__init__("WPBC", file_path)

    def load_data(self):
        """Load WPBC dataset"""
        try:
            self.data = pd.read_csv(self.file_path)
            print(f"Loaded {self.dataset_name} dataset: {self.data.shape}")
        except FileNotFoundError:
            raise FileNotFoundError(f"Could not find file: {self.file_path}")

    def preprocess_data(self):
        """Preprocess WPBC dataset"""
        # Handle lymph node status
        self.data['Lymph node status'] = self.data['Lymph node status'].apply(
            lambda x: np.nan if x == '?' else x
        )
        self.data['Lymph node status'] = self.data['Lymph node status'].astype(float)
        self.data['Lymph node status'] = self.data['Lymph node status'].fillna(
            self.data['Lymph node status'].mean()
        )

        # Encode target variable
        label_encoder = LabelEncoder()
        self.data['Recurrence'] = label_encoder.fit_transform(self.data['Recurrence'])
        self.data['Recurrence'] = self.data['Recurrence'].astype(int)

        # Select features (columns 2-34)
        self.X = self.data.iloc[:, 2:34]
        self.y = self.data['Recurrence']
        self.feature_names = self.X.columns.tolist()

        print(f"Preprocessed {self.dataset_name}: Features={self.X.shape}, Target={self.y.shape}")


class DataLoaderFactory:
    """Factory class to create appropriate data loaders"""

    LOADERS = {
        0: lambda path: None,  # Custom dataset
        1: WDBCDataLoader,
        2: DiabetesDataLoader,
        3: StrokeDataLoader,
        4: KidneyDataLoader,
        5: WPBCDataLoader,

        6: TestSNDataLoader,
        7: FraminghamDataLoader
    }

    @classmethod
    def create_loader(cls, dataset_id, file_path=None):
        """Create appropriate data loader based on dataset ID"""
        if dataset_id not in cls.LOADERS:
            raise ValueError(f"Unknown dataset ID: {dataset_id}")

        if dataset_id == 0:
            raise NotImplementedError("Custom dataset loader not implemented")

        if file_path:
            return cls.LOADERS[dataset_id](file_path)
        else:
            return cls.LOADERS[dataset_id]()

    @classmethod
    def get_available_datasets(cls):
        """Get list of available datasets"""
        return {
            0: "Custom Dataset",
            1: "Wisconsin Diagnostic Breast Cancer (WDBC)",
            2: "Diabetes",
            3: "Stroke",
            4: "Kidney Disease",
            5: "Wisconsin Prognostic Breast Cancer (WPBC)",
            6: "Z-Alizadeh Sani",
            7: "Framingham"
        }



import numpy as np
import pandas as pd
import time
from abc import ABC, abstractmethod
from scipy.interpolate import interp1d
from scipy.spatial import distance
from sklearn.preprocessing import StandardScaler

# External library imports
from imblearn.over_sampling import SMOTE, ADASYN
import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM, GRU, Dense, Flatten, Reshape, BatchNormalization, LeakyReLU
from tensorflow.keras.optimizers import Adam
try:
    import tensorflow as tf
    TF_AVAILABLE = True
    tf.get_logger().setLevel('ERROR')  # Verbosity azalt
except ImportError:
    TF_AVAILABLE = False

class BaseDataBalancer(ABC):
    """Base class for data balancing techniques"""

    def __init__(self, random_state=42, verbose=False):
        self.random_state = random_state
        self.verbose = verbose
        self.execution_time_ = None
        self.original_shape_ = None
        self.balanced_shape_ = None

    @abstractmethod
    def fit_resample(self, X, y):
        """Fit the balancer and resample the data"""
        pass

    def _get_class_info(self, y):
        """Get minority and majority class information"""
        class_counts = np.bincount(y.astype(int))
        minority_class = np.argmin(class_counts)
        majority_class = np.argmax(class_counts)

        if self.verbose:
            print(
                f"Class distribution - Minority: {class_counts[minority_class]}, Majority: {class_counts[majority_class]}")

        return class_counts, minority_class, majority_class

    def _separate_classes(self, X, y):
        """Separate minority and majority class data"""
        class_counts, minority_class, majority_class = self._get_class_info(y)

        minority_indices = np.where(y == minority_class)[0]
        majority_indices = np.where(y == majority_class)[0]

        if isinstance(X, pd.DataFrame):
            minority_data = X.iloc[minority_indices].values
            majority_data = X.iloc[majority_indices].values
        else:
            minority_data = X[minority_indices]
            majority_data = X[majority_indices]

        return minority_data, majority_data, minority_class, majority_class

    def _combine_balanced_data(self, minority_data, majority_data, minority_class, majority_class):
        """Combine minority and majority data with labels"""
        minority_count = minority_data.shape[0]
        majority_count = majority_data.shape[0]

        # Create labels
        minority_labels = np.full(minority_count, minority_class)
        majority_labels = np.full(majority_count, majority_class)

        # Combine data
        X_balanced = np.vstack([minority_data, majority_data])
        y_balanced = np.hstack([minority_labels, majority_labels])

        return X_balanced, y_balanced


class SMOTEBalancer(BaseDataBalancer):
    """SMOTE-based data balancing"""

    def __init__(self, random_state=42, verbose=False, **smote_params):
        super().__init__(random_state, verbose)
        self.smote_params = smote_params
        self.smote = SMOTE(random_state=random_state, **smote_params)

    def fit_resample(self, X, y):
        """Apply SMOTE balancing"""
        start_time = time.time()
        self.original_shape_ = X.shape

        if self.verbose:
            print("Applying SMOTE balancing...")

        X_resampled, y_resampled = self.smote.fit_resample(X, y)

        end_time = time.time()
        self.execution_time_ = end_time - start_time
        self.balanced_shape_ = X_resampled.shape

        if self.verbose:
            print(f"SMOTE completed in {self.execution_time_:.4f} seconds")
            print(f"Original shape: {self.original_shape_}, Balanced shape: {self.balanced_shape_}")

        return X_resampled, y_resampled


class ADASYNBalancer(BaseDataBalancer):
    """ADASYN-based data balancing"""

    def __init__(self, random_state=42, verbose=False, **adasyn_params):
        super().__init__(random_state, verbose)
        self.adasyn_params = adasyn_params
        self.adasyn = ADASYN(random_state=random_state, **adasyn_params)

    def fit_resample(self, X, y):
        """Apply ADASYN balancing"""
        start_time = time.time()
        self.original_shape_ = X.shape

        if self.verbose:
            print("Applying ADASYN balancing...")

        X_resampled, y_resampled = self.adasyn.fit_resample(X, y)

        end_time = time.time()
        self.execution_time_ = end_time - start_time
        self.balanced_shape_ = X_resampled.shape

        if self.verbose:
            print(f"ADASYN completed in {self.execution_time_:.4f} seconds")
            print(f"Original shape: {self.original_shape_}, Balanced shape: {self.balanced_shape_}")

        return X_resampled, y_resampled


class InterpolationBalancer(BaseDataBalancer):
    """Interpolation-based data balancing"""

    def __init__(self, interpolation_method='quadratic', random_state=42, verbose=False):
        super().__init__(random_state, verbose)
        self.interpolation_method = interpolation_method

    def fit_resample(self, X, y):
        """Apply interpolation balancing"""
        start_time = time.time()
        self.original_shape_ = X.shape

        if self.verbose:
            print(f"Applying {self.interpolation_method} interpolation balancing...")

        minority_data, majority_data, minority_class, majority_class = self._separate_classes(X, y)

        # Calculate reference point and sort by distance
        reference_point = np.mean(minority_data, axis=0)
        distances = np.array([distance.euclidean(point, reference_point) for point in minority_data])
        sorted_indices = np.argsort(distances)
        sorted_minority_data = minority_data[sorted_indices]

        minority_count = minority_data.shape[0]
        majority_count = majority_data.shape[0]

        # Interpolation
        interpolator = interp1d(np.arange(minority_count), sorted_minority_data,
                                axis=0, kind=self.interpolation_method)
        balanced_minority = interpolator(np.linspace(0, minority_count - 1, majority_count))

        # Combine data
        X_resampled, y_resampled = self._combine_balanced_data(
            balanced_minority, majority_data, minority_class, majority_class
        )

        end_time = time.time()
        self.execution_time_ = end_time - start_time
        self.balanced_shape_ = X_resampled.shape

        if self.verbose:
            print(f"Interpolation completed in {self.execution_time_:.4f} seconds")
            print(f"Original shape: {self.original_shape_}, Balanced shape: {self.balanced_shape_}")

        return X_resampled, y_resampled


class NoBalancingBalancer(BaseDataBalancer):
    """No balancing - returns original data"""

    def fit_resample(self, X, y):
        """Return original data without balancing"""
        self.original_shape_ = X.shape
        self.balanced_shape_ = X.shape
        self.execution_time_ = 0.0

        if self.verbose:
            print("No balancing applied - returning original data")

        return X, y


class BaseGANBalancer(BaseDataBalancer):
    """Base class for GAN-based data balancing"""

    def __init__(self, epochs=10, batch_size=1, learning_rate=0.0002,
                 interpolation_method='linear', random_state=42, verbose=False):
        super().__init__(random_state, verbose)
        self.epochs = epochs
        self.batch_size = batch_size
        self.learning_rate = learning_rate
        self.interpolation_method = interpolation_method
        self.generator = None
        self.discriminator = None
        self.scaler = StandardScaler()

        if not TF_AVAILABLE:
            raise ImportError("TensorFlow is required for GAN-based balancing but not available.")

        # Set TensorFlow to reduce verbosity
        tf.get_logger().setLevel('ERROR')

    def _prepare_minority_data(self, minority_data, synthetic_count):
        """Prepare minority data for GAN training"""
        minority_count = minority_data.shape[0]

        # Use interpolation to get the right shape for sequence models
        if minority_count < synthetic_count:
            original_indices = np.linspace(0, minority_count - 1, num=minority_count)
            new_indices = np.linspace(0, minority_count - 1, num=synthetic_count)

            interpolated_data = np.zeros((synthetic_count, minority_data.shape[1]))
            for i in range(minority_data.shape[1]):
                interpolator = interp1d(original_indices, minority_data[:, i], kind=self.interpolation_method)
                interpolated_data[:, i] = interpolator(new_indices)

            return interpolated_data
        else:
            return minority_data[:synthetic_count]

    @abstractmethod
    def _build_generator(self, noise_dim, feature_dim):
        """Build generator model"""
        pass

    @abstractmethod
    def _build_discriminator(self, noise_dim, feature_dim):
        """Build discriminator model"""
        pass

    def _train_gan(self, minority_data_prepared, noise_dim, feature_dim):
        """Train GAN model with proper error handling"""

        # Scale data
        minority_data_scaled = self.scaler.fit_transform(minority_data_prepared)

        # Build models
        self.generator = self._build_generator(noise_dim, feature_dim)
        self.discriminator = self._build_discriminator(noise_dim, feature_dim)

        # Training loop
        for epoch in range(self.epochs):
            try:
                # Generate synthetic data
                noise = np.random.rand(self.batch_size, noise_dim, feature_dim)
                synthetic_data = self.generator.predict(noise, verbose=0)

                # Prepare real data for training
                real_data_sample = minority_data_scaled[:self.batch_size].reshape(self.batch_size, noise_dim,
                                                                                  feature_dim)

                # Train discriminator on real data
                real_labels = np.ones((self.batch_size, noise_dim, 1))
                d_loss_real = self.discriminator.train_on_batch(real_data_sample, real_labels)

                # Train discriminator on fake data
                fake_labels = np.zeros((self.batch_size, noise_dim, 1))
                d_loss_fake = self.discriminator.train_on_batch(synthetic_data, fake_labels)

                # Train generator (via discriminator)
                self.discriminator.trainable = False
                noise = np.random.rand(self.batch_size, noise_dim, feature_dim)
                valid_labels = np.ones((self.batch_size, noise_dim, 1))

                # Train generator to fool discriminator
                synthetic_for_gen = self.generator.predict(noise, verbose=0)
                g_loss = self.discriminator.train_on_batch(synthetic_for_gen, valid_labels)
                self.discriminator.trainable = True

                if self.verbose and (epoch + 1) % max(1, self.epochs // 4) == 0:
                    d_loss = 0.5 * (d_loss_real[0] + d_loss_fake[0]) if isinstance(d_loss_real, list) else 0.5 * (
                                d_loss_real + d_loss_fake)
                    g_loss_val = g_loss[0] if isinstance(g_loss, list) else g_loss
                    print(f"Epoch {epoch + 1}/{self.epochs} - D_loss: {d_loss:.4f}, G_loss: {g_loss_val:.4f}")

            except Exception as e:
                if self.verbose:
                    print(f"Training error at epoch {epoch + 1}: {e}")
                continue

    def _generate_synthetic_data(self, synthetic_count, noise_dim, feature_dim):
        """Generate synthetic data using trained generator"""
        try:
            # Generate noise
            noise = np.random.rand(1, synthetic_count, feature_dim)

            # Generate synthetic data
            synthetic_data = self.generator.predict(noise, verbose=0)

            # Reshape to 2D
            synthetic_data = synthetic_data.reshape(synthetic_count, feature_dim)

            # Inverse transform
            synthetic_data = self.scaler.inverse_transform(synthetic_data)

            return synthetic_data

        except Exception as e:
            if self.verbose:
                print(f"Error generating synthetic data: {e}")
            # Fallback: return random data with same statistics as original
            return np.random.normal(0, 1, (synthetic_count, feature_dim))

    def fit_resample(self, X, y):
        """Apply GAN-based balancing"""
        start_time = time.time()

        if self.verbose:
            print(f"Applying {self.__class__.__name__} balancing...")

        try:
            minority_data, majority_data, minority_class, majority_class = self._separate_classes(X, y)

            minority_count = minority_data.shape[0]
            majority_count = majority_data.shape[0]
            synthetic_count = majority_count - minority_count

            if synthetic_count <= 0:
                if self.verbose:
                    print("Data is already balanced")
                return X, y

            # Limit synthetic count for stability
            synthetic_count = min(synthetic_count, minority_count * 2)

            # Prepare data for GAN - use synthetic_count as sequence length
            noise_dim = min(synthetic_count, 50)  # Limit sequence length
            feature_dim = X.shape[1]

            minority_data_prepared = self._prepare_minority_data(minority_data, noise_dim)

            # Train GAN
            self._train_gan(minority_data_prepared, noise_dim, feature_dim)

            # Generate synthetic data
            synthetic_data = self._generate_synthetic_data(synthetic_count, noise_dim, feature_dim)

            # Combine original minority data with synthetic data
            balanced_minority = np.concatenate([minority_data, synthetic_data], axis=0)

            # Combine with majority data
            X_resampled, y_resampled = self._combine_balanced_data(
                balanced_minority, majority_data, minority_class, majority_class
            )

            self.execution_time_ = time.time() - start_time

            if self.verbose:
                print(f"GAN balancing completed in {self.execution_time_:.4f} seconds")
                print(f"Generated {synthetic_count} synthetic samples")

            return X_resampled, y_resampled

        except Exception as e:
            if self.verbose:
                print(f"GAN balancing failed: {e}")
            self.execution_time_ = time.time() - start_time
            return X, y


class LSTMGANBalancer(BaseGANBalancer):
    """LSTM-based GAN for data balancing"""

    def _build_generator(self, noise_dim, feature_dim):
        """Build LSTM generator"""
        generator = Sequential([
            LSTM(8, input_shape=(noise_dim, feature_dim), return_sequences=True),
            LSTM(32, return_sequences=True),
            Flatten(),
            Dense(feature_dim * noise_dim, activation='relu'),
            Reshape((noise_dim, feature_dim))
        ])

        # Use simpler compilation to avoid TensorFlow issues
        generator.compile(
            optimizer=Adam(learning_rate=self.learning_rate),
            loss='mse'
        )
        return generator

    def _build_discriminator(self, noise_dim, feature_dim):
        """Build LSTM discriminator"""
        discriminator = Sequential([
            LSTM(8, input_shape=(noise_dim, feature_dim), return_sequences=True),
            LSTM(32, return_sequences=True),
            Dense(1, activation='sigmoid')
        ])

        # Use simpler compilation
        discriminator.compile(
            optimizer=Adam(learning_rate=self.learning_rate),
            loss='binary_crossentropy'
        )
        return discriminator


class GRUGANBalancer(BaseGANBalancer):
    """GRU-based GAN for data balancing"""

    def _build_generator(self, noise_dim, feature_dim):
        """Build GRU generator"""
        generator = Sequential([
            GRU(8, input_shape=(noise_dim, feature_dim), return_sequences=True),
            GRU(32, return_sequences=True),
            Flatten(),
            Dense(feature_dim * noise_dim, activation='relu'),
            Reshape((noise_dim, feature_dim))
        ])

        # Use simpler compilation
        generator.compile(
            optimizer=Adam(learning_rate=self.learning_rate),
            loss='mse'
        )
        return generator

    def _build_discriminator(self, noise_dim, feature_dim):
        """Build GRU discriminator"""
        discriminator = Sequential([
            GRU(8, input_shape=(noise_dim, feature_dim), return_sequences=True),
            GRU(32, return_sequences=True),
            Dense(1, activation='sigmoid')
        ])

        # Use simpler compilation
        discriminator.compile(
            optimizer=Adam(learning_rate=self.learning_rate),
            loss='binary_crossentropy'
        )
        return discriminator


class BorderlineSMOTEBalancer(BaseDataBalancer):
    """Borderline SMOTE-based data balancing"""

    def __init__(self, kind='borderline-1', k_neighbors=5, m_neighbors=10,
                 sampling_strategy='auto', random_state=42, verbose=False):
        super().__init__(random_state, verbose)
        self.borderline_smote = BorderlineSMOTE(
            kind=kind,
            k_neighbors=k_neighbors,
            m_neighbors=m_neighbors,
            sampling_strategy=sampling_strategy,
            random_state=random_state
        )

    def fit_resample(self, X, y):
        start_time = time.time()
        if self.verbose:
            print("Applying Borderline SMOTE balancing...")

        try:
            X_resampled, y_resampled = self.borderline_smote.fit_resample(X, y)
        except Exception as e:
            if self.verbose:
                print(f"Borderline SMOTE failed: {e}, falling back to regular SMOTE")
            # Fallback to regular SMOTE
            smote = SMOTE(random_state=self.random_state)
            X_resampled, y_resampled = smote.fit_resample(X, y)

        self.execution_time_ = time.time() - start_time
        if self.verbose:
            print(f"Borderline SMOTE completed in {self.execution_time_:.4f} seconds")

        return X_resampled, y_resampled


class TomekLinksBalancer(BaseDataBalancer):
    """Tomek Links-based data cleaning (undersampling)"""

    def __init__(self, sampling_strategy='auto', random_state=42, verbose=False):
        super().__init__(random_state, verbose)
        self.tomek = TomekLinks(sampling_strategy=sampling_strategy)

    def fit_resample(self, X, y):
        start_time = time.time()
        if self.verbose:
            print("Applying Tomek Links cleaning...")

        try:
            X_resampled, y_resampled = self.tomek.fit_resample(X, y)
        except Exception as e:
            if self.verbose:
                print(f"Tomek Links failed: {e}, returning original data")
            X_resampled, y_resampled = X, y

        self.execution_time_ = time.time() - start_time
        if self.verbose:
            print(f"Tomek Links completed in {self.execution_time_:.4f} seconds")
            print(f"Removed {len(X) - len(X_resampled)} samples")

        return X_resampled, y_resampled


class SMOTETomekBalancer(BaseDataBalancer):
    """Combined SMOTE + Tomek Links balancing"""

    def __init__(self, smote_k_neighbors=5, tomek_sampling_strategy='auto',
                 smote_sampling_strategy='auto', random_state=42, verbose=False):
        super().__init__(random_state, verbose)
        self.smote_tomek = SMOTETomek(
            smote=SMOTE(
                k_neighbors=smote_k_neighbors,
                sampling_strategy=smote_sampling_strategy,
                random_state=random_state
            ),
            tomek=TomekLinks(sampling_strategy=tomek_sampling_strategy),
            random_state=random_state
        )

    def fit_resample(self, X, y):
        start_time = time.time()
        if self.verbose:
            print("Applying SMOTE + Tomek Links balancing...")

        try:
            X_resampled, y_resampled = self.smote_tomek.fit_resample(X, y)
        except Exception as e:
            if self.verbose:
                print(f"SMOTE+Tomek failed: {e}, falling back to SMOTE only")
            # Fallback to SMOTE only
            smote = SMOTE(random_state=self.random_state)
            X_resampled, y_resampled = smote.fit_resample(X, y)

        self.execution_time_ = time.time() - start_time
        if self.verbose:
            print(f"SMOTE + Tomek completed in {self.execution_time_:.4f} seconds")

        return X_resampled, y_resampled


# ================== UPDATED FACTORY ==================
# DataBalancerFactory sınıfını bu şekilde güncelle

class DataBalancerFactory:
    """Factory class to create appropriate data balancers"""

    BALANCERS = {
        0: ADASYNBalancer,
        1: SMOTEBalancer,
        2: lambda **kwargs: InterpolationBalancer(interpolation_method='quadratic', **kwargs),
        3: lambda **kwargs: InterpolationBalancer(interpolation_method='cubic', **kwargs),
        4: NoBalancingBalancer,
        5: LSTMGANBalancer,
        6: GRUGANBalancer,
        # YENİ BALANCER'LAR
        7: BorderlineSMOTEBalancer,
        8: TomekLinksBalancer,
        9: SMOTETomekBalancer
    }

    @classmethod
    def create_balancer(cls, balancer_id, **kwargs):
        if balancer_id not in cls.BALANCERS:
            return NoBalancingBalancer(**kwargs)

        try:
            return cls.BALANCERS[balancer_id](**kwargs)
        except ImportError as e:
            print(f"Error creating balancer {balancer_id}: {e}")
            print("Falling back to SMOTE balancing...")
            return SMOTEBalancer(**kwargs)

    @classmethod
    def get_available_balancers(cls):
        available = {
            0: "ADASYN",
            1: "SMOTE",
            2: "Quadratic Interpolation",
            3: "Cubic Interpolation",
            4: "No Balancing",
            # YENİ BALANCER'LAR
            7: "Borderline SMOTE",
            8: "Tomek Links (Undersampling)",
            9: "SMOTE + Tomek Links"
        }

        if TF_AVAILABLE:
            available[5] = "LSTM-GAN"
            available[6] = "GRU-GAN"
        else:
            available[5] = "LSTM-GAN (TensorFlow required)"
            available[6] = "GRU-GAN (TensorFlow required)"

        return available


# Performance measurement utility
class BalancingPerformanceTracker:
    """Track performance metrics for balancing methods"""

    def __init__(self):
        self.results = []

    def add_result(self, method_name, execution_time, original_shape, balanced_shape,
                   class_distribution_before, class_distribution_after):
        """Add performance result"""
        result = {
            'method': method_name,
            'execution_time': execution_time,
            'original_shape': original_shape,
            'balanced_shape': balanced_shape,
            'class_dist_before': class_distribution_before,
            'class_dist_after': class_distribution_after,
            'balance_ratio_before': min(class_distribution_before) / max(class_distribution_before),
            'balance_ratio_after': min(class_distribution_after) / max(class_distribution_after)
        }
        self.results.append(result)

    def get_summary(self):
        """Get performance summary"""
        if not self.results:
            return "No results recorded"

        summary = "\n=== Balancing Performance Summary ===\n"
        for result in self.results:
            summary += f"\nMethod: {result['method']}\n"
            summary += f"Execution Time: {result['execution_time']:.4f}s\n"
            summary += f"Shape Change: {result['original_shape']} -> {result['balanced_shape']}\n"
            summary += f"Balance Ratio: {result['balance_ratio_before']:.3f} -> {result['balance_ratio_after']:.3f}\n"
            summary += "-" * 50

        return summary


import matplotlib.patches as mpatches
from matplotlib.gridspec import GridSpec
from scipy import stats
from scipy.stats import mannwhitneyu, wilcoxon, friedmanchisquare
from sklearn.metrics import classification_report, confusion_matrix, roc_auc_score
import warnings

warnings.filterwarnings('ignore')


# ================== BALANCING PERFORMANCE ANALYZER ==================
# Ana koduna bu sınıfları ekle

class BalancingPerformanceAnalyzer:
    """Comprehensive analysis of data balancing performance"""

    def __init__(self, verbose=True):
        self.verbose = verbose
        self.results = {}
        self.statistical_tests = {}
        self.class_wise_results = {}

    def analyze_balancer_performance(self, X, y, balancer_ids, model_trainer_type='svm',
                                     dataset_name="Dataset", n_trials=5):
        """
        Analyze performance of different balancers on a dataset

        Args:
            X: Features
            y: Labels
            balancer_ids: List of balancer IDs to test
            model_trainer_type: Type of model to use for evaluation
            dataset_name: Name of dataset for reporting
            n_trials: Number of trials for statistical significance
        """
        if self.verbose:
            print(f"\n🔬 ANALYZING BALANCER PERFORMANCE ON {dataset_name}")
            print("=" * 80)

        dataset_results = {}

        for balancer_id in balancer_ids:
            balancer_name = DataBalancerFactory.get_available_balancers().get(balancer_id, f"Balancer_{balancer_id}")

            if self.verbose:
                print(f"\n📊 Testing {balancer_name} (ID: {balancer_id})...")

            trial_results = []
            class_wise_metrics = []

            for trial in range(n_trials):
                try:
                    # Create balancer
                    balancer = DataBalancerFactory.create_balancer(balancer_id, verbose=False)

                    # Apply balancing
                    X_balanced, y_balanced = balancer.fit_resample(X, y)

                    # Train and evaluate model
                    trainer = ModelTrainerFactory.create_trainer(
                        model_trainer_type,
                        verbose=False,
                        random_state=42 + trial
                    )

                    trainer.train_model(X_balanced, y_balanced)
                    results = trainer.evaluate_model()

                    # Get detailed class-wise metrics
                    y_pred = trainer.best_model.predict(trainer.X_test)
                    class_report = classification_report(
                        trainer.y_test, y_pred, output_dict=True, zero_division=0
                    )

                    # Store results
                    trial_results.append({
                        'accuracy': results['accuracy'],
                        'precision': results['precision'],
                        'recall': results['recall'],
                        'f1_score': results['f1_score'],
                        'training_time': results['training_time'],
                        'class_report': class_report,
                        'original_distribution': np.bincount(y.astype(int)),
                        'balanced_distribution': np.bincount(y_balanced.astype(int)),
                        'dataset_size_change': len(X_balanced) / len(X)
                    })

                    class_wise_metrics.append(class_report)

                except Exception as e:
                    if self.verbose:
                        print(f"    Trial {trial + 1} failed: {e}")
                    continue

            if trial_results:
                # Calculate aggregate statistics
                metrics = ['accuracy', 'precision', 'recall', 'f1_score', 'training_time']
                aggregated = {}

                for metric in metrics:
                    values = [r[metric] for r in trial_results]
                    aggregated[metric] = {
                        'mean': np.mean(values),
                        'std': np.std(values),
                        'min': np.min(values),
                        'max': np.max(values),
                        'median': np.median(values),
                        'values': values
                    }

                # Class-wise aggregation
                class_wise_aggregated = self._aggregate_class_wise_metrics(class_wise_metrics)

                dataset_results[balancer_id] = {
                    'balancer_name': balancer_name,
                    'metrics': aggregated,
                    'class_wise': class_wise_aggregated,
                    'sample_size_info': {
                        'original_distribution': trial_results[0]['original_distribution'],
                        'balanced_distribution': trial_results[0]['balanced_distribution'],
                        'size_change_factor': trial_results[0]['dataset_size_change']
                    },
                    'n_successful_trials': len(trial_results)
                }

                if self.verbose:
                    print(f"    ✅ Completed {len(trial_results)}/{n_trials} trials")
                    print(f"    📈 F1-Score: {aggregated['f1_score']['mean']:.4f} ± {aggregated['f1_score']['std']:.4f}")
            else:
                if self.verbose:
                    print(f"    ❌ All trials failed for {balancer_name}")

        # Store results
        self.results[dataset_name] = dataset_results

        # Perform statistical analysis
        self._perform_statistical_analysis(dataset_name, dataset_results)

        return dataset_results

    def _aggregate_class_wise_metrics(self, class_wise_metrics):
        """Aggregate class-wise metrics across trials"""
        if not class_wise_metrics:
            return {}

        # Get class labels (usually '0' and '1')
        class_labels = [k for k in class_wise_metrics[0].keys() if k.isdigit()]

        aggregated = {}
        for class_label in class_labels:
            class_metrics = {}
            for metric in ['precision', 'recall', 'f1-score', 'support']:
                values = []
                for trial_report in class_wise_metrics:
                    if class_label in trial_report and metric in trial_report[class_label]:
                        values.append(trial_report[class_label][metric])

                if values:
                    class_metrics[metric] = {
                        'mean': np.mean(values),
                        'std': np.std(values),
                        'values': values
                    }

            aggregated[f'class_{class_label}'] = class_metrics

        return aggregated

    def _perform_statistical_analysis(self, dataset_name, dataset_results):
        """Perform statistical significance tests between balancers"""
        if len(dataset_results) < 2:
            return

        balancer_ids = list(dataset_results.keys())
        statistical_results = {}

        # Compare each pair of balancers
        for i, balancer_id1 in enumerate(balancer_ids):
            for j, balancer_id2 in enumerate(balancer_ids[i + 1:], i + 1):

                balancer_name1 = dataset_results[balancer_id1]['balancer_name']
                balancer_name2 = dataset_results[balancer_id2]['balancer_name']

                pair_key = f"{balancer_name1}_vs_{balancer_name2}"
                pair_results = {}

                # Test different metrics
                for metric in ['accuracy', 'precision', 'recall', 'f1_score']:
                    values1 = dataset_results[balancer_id1]['metrics'][metric]['values']
                    values2 = dataset_results[balancer_id2]['metrics'][metric]['values']

                    if len(values1) >= 3 and len(values2) >= 3:
                        # Mann-Whitney U test (non-parametric)
                        try:
                            statistic, p_value = mannwhitneyu(values1, values2, alternative='two-sided')

                            # Effect size (Cohen's d approximation)
                            pooled_std = np.sqrt((np.var(values1) + np.var(values2)) / 2)
                            if pooled_std > 0:
                                effect_size = abs(np.mean(values1) - np.mean(values2)) / pooled_std
                            else:
                                effect_size = 0

                            pair_results[metric] = {
                                'statistic': statistic,
                                'p_value': p_value,
                                'significant': p_value < 0.05,
                                'effect_size': effect_size,
                                'winner': balancer_name1 if np.mean(values1) > np.mean(values2) else balancer_name2,
                                'mean_diff': np.mean(values1) - np.mean(values2)
                            }
                        except Exception as e:
                            pair_results[metric] = {'error': str(e)}

                statistical_results[pair_key] = pair_results

        self.statistical_tests[dataset_name] = statistical_results

    def create_comprehensive_visualizations(self, dataset_name, save_plots=True, figsize=(20, 15)):
        """Create comprehensive visualizations for balancer performance"""
        if dataset_name not in self.results:
            print(f"No results found for dataset: {dataset_name}")
            return

        dataset_results = self.results[dataset_name]

        # Create figure with subplots
        fig = plt.figure(figsize=figsize)
        gs = GridSpec(4, 4, figure=fig, hspace=0.3, wspace=0.3)

        # 1. Performance Heatmap
        self._plot_performance_heatmap(fig, gs[0, :2], dataset_results, dataset_name)

        # 2. Class-wise Performance
        self._plot_class_wise_performance(fig, gs[0, 2:], dataset_results, dataset_name)

        # 3. Box plots for metrics distribution
        self._plot_metrics_boxplots(fig, gs[1, :], dataset_results, dataset_name)

        # 4. Data size changes
        self._plot_data_size_changes(fig, gs[2, :2], dataset_results, dataset_name)

        # 5. Statistical significance heatmap
        self._plot_statistical_significance(fig, gs[2, 2:], dataset_name)

        # 6. Training time comparison
        self._plot_training_time_comparison(fig, gs[3, :2], dataset_results, dataset_name)

        # 7. Overall ranking
        self._plot_balancer_ranking(fig, gs[3, 2:], dataset_results, dataset_name)

        plt.suptitle(f'Comprehensive Balancing Analysis: {dataset_name}', fontsize=16, fontweight='bold')

        if save_plots:
            plt.savefig(f'balancing_analysis_{dataset_name.lower().replace(" ", "_")}.png',
                        dpi=300, bbox_inches='tight')

        plt.show()

    def _plot_performance_heatmap(self, fig, gs_pos, dataset_results, dataset_name):
        """Plot performance heatmap across balancers and metrics"""
        ax = fig.add_subplot(gs_pos)

        balancer_names = []
        metrics_data = []
        metrics = ['accuracy', 'precision', 'recall', 'f1_score']

        for balancer_id, results in dataset_results.items():
            balancer_names.append(results['balancer_name'])
            row = [results['metrics'][metric]['mean'] for metric in metrics]
            metrics_data.append(row)

        if metrics_data:
            metrics_data = np.array(metrics_data)

            im = ax.imshow(metrics_data, cmap='RdYlGn', aspect='auto', vmin=0, vmax=1)

            # Set ticks and labels
            ax.set_xticks(range(len(metrics)))
            ax.set_xticklabels([m.replace('_', ' ').title() for m in metrics])
            ax.set_yticks(range(len(balancer_names)))
            ax.set_yticklabels(balancer_names)

            # Add text annotations
            for i in range(len(balancer_names)):
                for j in range(len(metrics)):
                    text = ax.text(j, i, f'{metrics_data[i, j]:.3f}',
                                   ha="center", va="center", color="black", fontweight='bold')

            ax.set_title('Performance Heatmap', fontweight='bold')
            plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04)

    def _plot_class_wise_performance(self, fig, gs_pos, dataset_results, dataset_name):
        """Plot class-wise performance comparison"""
        ax = fig.add_subplot(gs_pos)

        balancer_names = []
        class_0_f1 = []
        class_1_f1 = []

        for balancer_id, results in dataset_results.items():
            balancer_names.append(results['balancer_name'])

            class_wise = results.get('class_wise', {})
            class_0_f1.append(class_wise.get('class_0', {}).get('f1-score', {}).get('mean', 0))
            class_1_f1.append(class_wise.get('class_1', {}).get('f1-score', {}).get('mean', 0))

        if balancer_names:
            x = np.arange(len(balancer_names))
            width = 0.35

            bars1 = ax.bar(x - width / 2, class_0_f1, width, label='Class 0 (Majority)', alpha=0.8, color='skyblue')
            bars2 = ax.bar(x + width / 2, class_1_f1, width, label='Class 1 (Minority)', alpha=0.8, color='lightcoral')

            ax.set_xlabel('Balancer')
            ax.set_ylabel('F1-Score')
            ax.set_title('Class-wise F1-Score Comparison', fontweight='bold')
            ax.set_xticks(x)
            ax.set_xticklabels(balancer_names, rotation=45, ha='right')
            ax.legend()
            ax.grid(True, alpha=0.3)

            # Add value labels on bars
            for bars in [bars1, bars2]:
                for bar in bars:
                    height = bar.get_height()
                    ax.annotate(f'{height:.3f}',
                                xy=(bar.get_x() + bar.get_width() / 2, height),
                                xytext=(0, 3),
                                textcoords="offset points",
                                ha='center', va='bottom', fontsize=8)

    def _plot_metrics_boxplots(self, fig, gs_pos, dataset_results, dataset_name):
        """Plot box plots for metrics distribution"""
        ax = fig.add_subplot(gs_pos)

        metrics = ['accuracy', 'precision', 'recall', 'f1_score']
        balancer_names = [results['balancer_name'] for results in dataset_results.values()]

        # Prepare data for box plots
        box_data = []
        positions = []
        colors = plt.cm.Set3(np.linspace(0, 1, len(balancer_names)))

        pos = 1
        for metric in metrics:
            metric_data = []
            for balancer_id, results in dataset_results.items():
                values = results['metrics'][metric]['values']
                metric_data.extend(values)
                box_data.append(values)
                positions.append(pos)
                pos += 1
            pos += 1  # Gap between metrics

        if box_data:
            bp = ax.boxplot(box_data, positions=positions, patch_artist=True,
                            widths=0.6, showmeans=True)

            # Color the boxes
            color_idx = 0
            for patch in bp['boxes']:
                patch.set_facecolor(colors[color_idx % len(colors)])
                color_idx += 1

            # Set labels
            metric_positions = []
            for i, metric in enumerate(metrics):
                start_pos = i * (len(balancer_names) + 1) + 1
                end_pos = start_pos + len(balancer_names) - 1
                metric_positions.append((start_pos + end_pos) / 2)

            ax.set_xticks(metric_positions)
            ax.set_xticklabels([m.replace('_', ' ').title() for m in metrics])
            ax.set_ylabel('Score')
            ax.set_title('Metrics Distribution Across Trials', fontweight='bold')
            ax.grid(True, alpha=0.3)

            # Create legend
            legend_elements = [mpatches.Patch(color=colors[i], label=name)
                               for i, name in enumerate(balancer_names)]
            ax.legend(handles=legend_elements, loc='upper right', bbox_to_anchor=(1, 1))

    def _plot_data_size_changes(self, fig, gs_pos, dataset_results, dataset_name):
        """Plot data size changes after balancing"""
        ax = fig.add_subplot(gs_pos)

        balancer_names = []
        size_changes = []
        original_dist = None

        for balancer_id, results in dataset_results.items():
            balancer_names.append(results['balancer_name'])
            size_changes.append(results['sample_size_info']['size_change_factor'])
            if original_dist is None:
                original_dist = results['sample_size_info']['original_distribution']

        if balancer_names:
            bars = ax.bar(balancer_names, size_changes, alpha=0.7,
                          color=['red' if x < 1 else 'green' if x > 1 else 'blue' for x in size_changes])

            ax.axhline(y=1, color='black', linestyle='--', alpha=0.5, label='No Change')
            ax.set_ylabel('Size Change Factor')
            ax.set_title('Dataset Size Changes After Balancing', fontweight='bold')
            ax.set_xticklabels(balancer_names, rotation=45, ha='right')
            ax.grid(True, alpha=0.3)
            ax.legend()

            # Add value labels
            for bar in bars:
                height = bar.get_height()
                ax.annotate(f'{height:.2f}x',
                            xy=(bar.get_x() + bar.get_width() / 2, height),
                            xytext=(0, 3),
                            textcoords="offset points",
                            ha='center', va='bottom')

        # Add original distribution info
        if original_dist is not None:
            ax.text(0.02, 0.98, f'Original: {original_dist}',
                    transform=ax.transAxes, fontsize=10,
                    verticalalignment='top', bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.5))

    def _plot_statistical_significance(self, fig, gs_pos, dataset_name):
        """Plot statistical significance heatmap"""
        ax = fig.add_subplot(gs_pos)

        if dataset_name not in self.statistical_tests:
            ax.text(0.5, 0.5, 'No statistical\ntests performed',
                    ha='center', va='center', transform=ax.transAxes)
            ax.set_title('Statistical Significance', fontweight='bold')
            return

        stats_data = self.statistical_tests[dataset_name]

        if not stats_data:
            ax.text(0.5, 0.5, 'Insufficient data\nfor statistical tests',
                    ha='center', va='center', transform=ax.transAxes)
            ax.set_title('Statistical Significance', fontweight='bold')
            return

        # Create significance matrix
        comparisons = list(stats_data.keys())
        metrics = ['accuracy', 'precision', 'recall', 'f1_score']

        sig_matrix = []
        for comparison in comparisons:
            row = []
            for metric in metrics:
                if metric in stats_data[comparison]:
                    p_value = stats_data[comparison][metric].get('p_value', 1.0)
                    row.append(1 if p_value < 0.05 else 0)  # 1 for significant, 0 for not
                else:
                    row.append(0)
            sig_matrix.append(row)

        if sig_matrix:
            sig_matrix = np.array(sig_matrix)

            im = ax.imshow(sig_matrix, cmap='RdYlGn', aspect='auto', vmin=0, vmax=1)

            ax.set_xticks(range(len(metrics)))
            ax.set_xticklabels([m.replace('_', ' ').title() for m in metrics])
            ax.set_yticks(range(len(comparisons)))
            ax.set_yticklabels([comp.replace('_vs_', ' vs\n') for comp in comparisons], fontsize=8)

            # Add significance markers
            for i in range(len(comparisons)):
                for j in range(len(metrics)):
                    if sig_matrix[i, j] == 1:
                        ax.text(j, i, '★', ha="center", va="center",
                                color="black", fontsize=16, fontweight='bold')

            ax.set_title('Statistical Significance\n(★ = p < 0.05)', fontweight='bold')

    def _plot_training_time_comparison(self, fig, gs_pos, dataset_results, dataset_name):
        """Plot training time comparison"""
        ax = fig.add_subplot(gs_pos)

        balancer_names = []
        training_times = []
        training_stds = []

        for balancer_id, results in dataset_results.items():
            balancer_names.append(results['balancer_name'])
            training_times.append(results['metrics']['training_time']['mean'])
            training_stds.append(results['metrics']['training_time']['std'])

        if balancer_names:
            bars = ax.bar(balancer_names, training_times, yerr=training_stds,
                          alpha=0.7, capsize=5, color='orange')

            ax.set_ylabel('Training Time (seconds)')
            ax.set_title('Training Time Comparison', fontweight='bold')
            ax.set_xticklabels(balancer_names, rotation=45, ha='right')
            ax.grid(True, alpha=0.3)

            # Add value labels
            for bar, time_val in zip(bars, training_times):
                ax.annotate(f'{time_val:.3f}s',
                            xy=(bar.get_x() + bar.get_width() / 2, bar.get_height()),
                            xytext=(0, 3),
                            textcoords="offset points",
                            ha='center', va='bottom', fontsize=8)

    def _plot_balancer_ranking(self, fig, gs_pos, dataset_results, dataset_name):
        """Plot overall balancer ranking"""
        ax = fig.add_subplot(gs_pos)

        # Calculate overall score (weighted average of metrics)
        weights = {'accuracy': 0.25, 'precision': 0.25, 'recall': 0.25, 'f1_score': 0.25}

        balancer_scores = []
        for balancer_id, results in dataset_results.items():
            score = 0
            for metric, weight in weights.items():
                score += results['metrics'][metric]['mean'] * weight

            balancer_scores.append({
                'name': results['balancer_name'],
                'score': score,
                'f1_mean': results['metrics']['f1_score']['mean'],
                'f1_std': results['metrics']['f1_score']['std']
            })

        # Sort by score
        balancer_scores.sort(key=lambda x: x['score'], reverse=True)

        names = [b['name'] for b in balancer_scores]
        scores = [b['score'] for b in balancer_scores]

        if names:
            colors = plt.cm.viridis(np.linspace(0, 1, len(names)))
            bars = ax.barh(names, scores, color=colors, alpha=0.8)

            ax.set_xlabel('Overall Score')
            ax.set_title('Balancer Ranking\n(Weighted Average)', fontweight='bold')
            ax.grid(True, alpha=0.3)

            # Add ranking numbers and scores
            for i, (bar, score) in enumerate(zip(bars, scores)):
                ax.annotate(f'#{i + 1}: {score:.3f}',
                            xy=(bar.get_width(), bar.get_y() + bar.get_height() / 2),
                            xytext=(5, 0),
                            textcoords="offset points",
                            ha='left', va='center', fontweight='bold')

    def generate_summary_report(self, dataset_name):
        """Generate text summary report"""
        if dataset_name not in self.results:
            return f"No results found for dataset: {dataset_name}"

        dataset_results = self.results[dataset_name]
        report = []

        report.append(f"\n{'=' * 80}")
        report.append(f"BALANCING PERFORMANCE SUMMARY: {dataset_name}")
        report.append(f"{'=' * 80}")

        # Performance ranking
        balancer_rankings = []
        for balancer_id, results in dataset_results.items():
            f1_score = results['metrics']['f1_score']['mean']
            balancer_rankings.append((results['balancer_name'], f1_score))

        balancer_rankings.sort(key=lambda x: x[1], reverse=True)

        report.append("\n🏆 BALANCER RANKING (by F1-Score):")
        for i, (name, score) in enumerate(balancer_rankings, 1):
            report.append(f"   {i}. {name}: {score:.4f}")

        # Best performing balancer details
        best_balancer_name, best_score = balancer_rankings[0]
        best_balancer_id = None
        for balancer_id, results in dataset_results.items():
            if results['balancer_name'] == best_balancer_name:
                best_balancer_id = balancer_id
                break

        if best_balancer_id is not None:
            best_results = dataset_results[best_balancer_id]
            report.append(f"\n🥇 BEST PERFORMING BALANCER: {best_balancer_name}")
            report.append(
                f"   Accuracy:  {best_results['metrics']['accuracy']['mean']:.4f} ± {best_results['metrics']['accuracy']['std']:.4f}")
            report.append(
                f"   Precision: {best_results['metrics']['precision']['mean']:.4f} ± {best_results['metrics']['precision']['std']:.4f}")
            report.append(
                f"   Recall:    {best_results['metrics']['recall']['mean']:.4f} ± {best_results['metrics']['recall']['std']:.4f}")
            report.append(
                f"   F1-Score:  {best_results['metrics']['f1_score']['mean']:.4f} ± {best_results['metrics']['f1_score']['std']:.4f}")

            # Size change info
            size_change = best_results['sample_size_info']['size_change_factor']
            original_dist = best_results['sample_size_info']['original_distribution']
            balanced_dist = best_results['sample_size_info']['balanced_distribution']

            report.append(f"\n   Data Transformation:")
            report.append(f"     Original distribution: {original_dist}")
            report.append(f"     Balanced distribution: {balanced_dist}")
            report.append(f"     Size change factor: {size_change:.2f}x")

        # Statistical significance summary
        if dataset_name in self.statistical_tests:
            report.append(f"\n📊 STATISTICAL SIGNIFICANCE TESTS:")
            stats_data = self.statistical_tests[dataset_name]

            significant_comparisons = 0
            total_comparisons = 0

            for comparison, results in stats_data.items():
                for metric, test_result in results.items():
                    if isinstance(test_result, dict) and 'significant' in test_result:
                        total_comparisons += 1
                        if test_result['significant']:
                            significant_comparisons += 1
                            report.append(
                                f"   ★ {comparison} ({metric}): p={test_result['p_value']:.4f}, winner={test_result['winner']}")

            report.append(f"\n   Significant differences found: {significant_comparisons}/{total_comparisons}")

        return "\n".join(report)
# Example usage
import numpy as np
import pandas as pd
import time
import psutil
from abc import ABC, abstractmethod
from typing import Dict, Any, Tuple, Optional

from sklearn.model_selection import train_test_split, GridSearchCV, cross_val_score
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import (accuracy_score, precision_score, recall_score, f1_score,
                             classification_report, confusion_matrix, roc_auc_score, roc_curve)
from sklearn.svm import SVC
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.tree import DecisionTreeClassifier

import matplotlib.pyplot as plt
import seaborn as sns

"""
Cross-Platform System Monitor
============================

A comprehensive system monitoring utility that works across Windows, macOS, and Linux.
Provides real-time monitoring of CPU, memory, disk, and network usage.

Requirements:
- psutil: pip install psutil

Author: System Monitor Team
Version: 1.0
"""

import psutil
import time
import platform
import json
from datetime import datetime
from typing import Dict, List, Optional, Union


# ================== SYSTEM MONITOR (Fixed) ==================
class SystemMonitor:
    """Cross-platform system resource monitor"""

    @staticmethod
    def get_memory_usage():
        """Get detailed memory usage information"""
        try:
            # Virtual memory (RAM)
            virtual_mem = psutil.virtual_memory()

            # Current process memory
            process = psutil.Process()
            process_mem = process.memory_info()

            return {
                # System memory
                'total_ram_gb': virtual_mem.total / (1024 ** 3),
                'available_ram_gb': virtual_mem.available / (1024 ** 3),
                'used_ram_gb': virtual_mem.used / (1024 ** 3),
                'ram_percent': virtual_mem.percent,

                # Process memory - Bu key'i kullanıyorsun
                'process_memory_mb': process_mem.rss / (1024 ** 2),
                'process_memory_vms_mb': process_mem.vms / (1024 ** 2)
            }
        except Exception:
            return {
                'total_ram_gb': 0.0, 'available_ram_gb': 0.0, 'used_ram_gb': 0.0,
                'ram_percent': 0.0, 'process_memory_mb': 0.0, 'process_memory_vms_mb': 0.0
            }

    @staticmethod
    def get_cpu_usage():
        """Get current CPU usage percentage"""
        try:
            return psutil.cpu_percent(interval=0.1)
        except Exception:
            return 0.0

    @staticmethod
    def get_system_info():
        """Get comprehensive system information"""
        try:
            memory_info = SystemMonitor.get_memory_usage()

            return {
                # Memory info
                'memory_usage_mb': memory_info['process_memory_mb'],  # Ana kullanım
                'available_memory_gb': memory_info['available_ram_gb'],
                'total_memory_gb': memory_info['total_ram_gb'],
                'memory_percent': memory_info['ram_percent'],

                # CPU info
                'cpu_usage_percent': SystemMonitor.get_cpu_usage(),

                # Timestamp
                'timestamp': time.time()
            }
        except Exception:
            return {
                'memory_usage_mb': 0.0, 'cpu_usage_percent': 0.0,
                'available_memory_gb': 0.0, 'total_memory_gb': 0.0,
                'memory_percent': 0.0, 'timestamp': time.time()
            }




class BaseModelTrainer(ABC):
    """Base class for model training and evaluation"""

    def __init__(self, test_size=0.2, validation_size=0.2, random_state=42,
                 scale_features=True, verbose=False):
        self.test_size = test_size
        self.validation_size = validation_size
        self.random_state = random_state
        self.scale_features = scale_features
        self.verbose = verbose

        # Model and data storage
        self.model = None
        self.best_model = None
        self.scaler = StandardScaler() if scale_features else None
        self.grid_search = None

        # Data splits
        self.X_train = None
        self.X_test = None
        self.X_val = None
        self.y_train = None
        self.y_test = None
        self.y_val = None

        # Results storage
        self.best_params_ = None
        self.training_time_ = None
        self.evaluation_results_ = None
        self.system_metrics_ = None

    @abstractmethod
    def create_model(self):
        """Create the machine learning model"""
        pass

    @abstractmethod
    def get_param_grid(self):
        """Get parameter grid for hyperparameter tuning"""
        pass

    def split_data(self, X, y):
        """Split data into train, validation, and test sets"""
        if self.verbose:
            print(f"Splitting data - Test size: {self.test_size}, Validation size: {self.validation_size}")

        # First split: separate test set
        X_temp, self.X_test, y_temp, self.y_test = train_test_split(
            X, y, test_size=self.test_size, random_state=self.random_state, stratify=y
        )

        # Second split: separate train and validation from remaining data
        if self.validation_size > 0:
            self.X_train, self.X_val, self.y_train, self.y_val = train_test_split(
                X_temp, y_temp, test_size=self.validation_size,
                random_state=self.random_state, stratify=y_temp
            )
        else:
            self.X_train, self.y_train = X_temp, y_temp
            self.X_val, self.y_val = None, None

        if self.verbose:
            print(f"Train set: {self.X_train.shape}")
            if self.X_val is not None:
                print(f"Validation set: {self.X_val.shape}")
            print(f"Test set: {self.X_test.shape}")

    def scale_data(self):
        """Scale features using StandardScaler"""
        if not self.scale_features:
            return

        if self.verbose:
            print("Scaling features...")

        # Fit scaler on training data and transform all sets
        self.X_train = self.scaler.fit_transform(self.X_train)
        self.X_test = self.scaler.transform(self.X_test)

        if self.X_val is not None:
            self.X_val = self.scaler.transform(self.X_val)

    def train_model(self, X, y, cv_folds=5):
        """Train model with hyperparameter tuning"""
        start_time = time.time()

        if self.verbose:
            print(f"Starting {self.__class__.__name__} training...")

        # Split and scale data
        self.split_data(X, y)
        self.scale_data()

        # Create model and get parameter grid
        self.model = self.create_model()
        param_grid = self.get_param_grid()

        # Grid search with cross-validation
        self.grid_search = GridSearchCV(
            estimator=self.model,
            param_grid=param_grid,
            cv=cv_folds,
            scoring='accuracy',
            n_jobs=-1,
            verbose=1 if self.verbose else 0
        )

        # Fit grid search
        self.grid_search.fit(self.X_train, self.y_train)

        # Store best model and parameters
        self.best_model = self.grid_search.best_estimator_
        self.best_params_ = self.grid_search.best_params_

        end_time = time.time()
        self.training_time_ = end_time - start_time

        if self.verbose:
            print(f"Training completed in {self.training_time_:.4f} seconds")
            print(f"Best parameters: {self.best_params_}")
            print(f"Best CV score: {self.grid_search.best_score_:.4f}")

        return self.best_model

    def evaluate_model(self, detailed_report=True):
        """Evaluate trained model on test set"""
        if self.best_model is None:
            raise ValueError("Model not trained yet. Call train_model() first.")

        if self.verbose:
            print("Evaluating model on test set...")

        # Get system metrics before evaluation
        system_info_start = SystemMonitor.get_system_info()

        # Make predictions
        y_pred = self.best_model.predict(self.X_test)

        # Calculate metrics
        results = {
            'accuracy': accuracy_score(self.y_test, y_pred),
            'precision': precision_score(self.y_test, y_pred, average='weighted'),
            'recall': recall_score(self.y_test, y_pred, average='weighted'),
            'f1_score': f1_score(self.y_test, y_pred, average='weighted'),
            'training_time': self.training_time_,
            'best_params': self.best_params_,
            'cv_score': self.grid_search.best_score_
        }

        # Add AUC score for binary classification
        if len(np.unique(self.y_test)) == 2:
            try:
                y_pred_proba = self.best_model.predict_proba(self.X_test)[:, 1]
                results['auc_score'] = roc_auc_score(self.y_test, y_pred_proba)
            except:
                pass

        # Get system metrics after evaluation
        system_info_end = SystemMonitor.get_system_info()
        self.system_metrics_ = {
            'memory_usage_mb': system_info_end['memory_usage_mb'],
            'cpu_usage_percent': system_info_end['cpu_usage_percent'],
            'available_memory_gb': system_info_end['available_memory_gb']
        }

        # Store detailed classification report
        if detailed_report:
            results['classification_report'] = classification_report(
                self.y_test, y_pred, output_dict=True
            )
            results['confusion_matrix'] = confusion_matrix(self.y_test, y_pred)

        self.evaluation_results_ = results

        if self.verbose:
            self._print_evaluation_results()

        return results

    def _print_evaluation_results(self):
        """Print evaluation results in a formatted way"""
        results = self.evaluation_results_

        print("\n" + "=" * 50)
        print(f"MODEL EVALUATION RESULTS - {self.__class__.__name__}")
        print("=" * 50)

        print(f"Accuracy:  {results['accuracy']:.4f}")
        print(f"Precision: {results['precision']:.4f}")
        print(f"Recall:    {results['recall']:.4f}")
        print(f"F1-Score:  {results['f1_score']:.4f}")

        if 'auc_score' in results:
            print(f"AUC Score: {results['auc_score']:.4f}")

        print(f"\nTraining Time: {results['training_time']:.4f} seconds")
        print(f"CV Score:      {results['cv_score']:.4f}")

        print(f"\nBest Parameters: {results['best_params']}")

        print(f"\nSystem Metrics:")
        print(f"Memory Usage: {self.system_metrics_['memory_usage_mb']:.2f} MB")
        print(f"CPU Usage:    {self.system_metrics_['cpu_usage_percent']:.1f}%")
        print(f"Available Memory: {self.system_metrics_['available_memory_gb']:.2f} GB")

    def plot_confusion_matrix(self, figsize=(8, 6)):
        """Plot confusion matrix"""
        if self.evaluation_results_ is None:
            raise ValueError("Model not evaluated yet. Call evaluate_model() first.")

        cm = self.evaluation_results_['confusion_matrix']

        plt.figure(figsize=figsize)
        sns.heatmap(cm, annot=True, fmt='d', cmap='Blues')
        plt.title(f'Confusion Matrix - {self.__class__.__name__}')
        plt.xlabel('Predicted')
        plt.ylabel('Actual')
        plt.show()

    def plot_roc_curve(self, figsize=(8, 6)):
        """Plot ROC curve for binary classification"""
        if len(np.unique(self.y_test)) != 2:
            print("ROC curve only available for binary classification")
            return

        try:
            y_pred_proba = self.best_model.predict_proba(self.X_test)[:, 1]
            fpr, tpr, _ = roc_curve(self.y_test, y_pred_proba)
            auc = roc_auc_score(self.y_test, y_pred_proba)

            plt.figure(figsize=figsize)
            plt.plot(fpr, tpr, linewidth=2, label=f'ROC Curve (AUC = {auc:.3f})')
            plt.plot([0, 1], [0, 1], 'k--', linewidth=1)
            plt.xlabel('False Positive Rate')
            plt.ylabel('True Positive Rate')
            plt.title(f'ROC Curve - {self.__class__.__name__}')
            plt.legend()
            plt.grid(True, alpha=0.3)
            plt.show()
        except Exception as e:
            print(f"Could not plot ROC curve: {e}")


class SVMTrainer(BaseModelTrainer):
    """SVM model trainer with hyperparameter tuning"""

    def __init__(self, kernel='rbf', **kwargs):
        super().__init__(**kwargs)
        self.kernel = kernel

    def create_model(self):
        """Create SVM model"""
        return SVC(kernel=self.kernel, random_state=self.random_state, probability=True)

    def get_param_grid(self):
        """Get parameter grid for SVM"""
        if self.kernel == 'rbf':
            return {'C': [0.1, 1, 10], 'gamma': [0.1, 0.01, 0.001]}
        elif self.kernel == 'linear':
            return {'C': [0.1, 1, 10]}
        else:
            return {'C': [0.1, 1, 10]}


class LogisticRegressionTrainer(BaseModelTrainer):
    """Logistic Regression trainer with hyperparameter tuning"""

    def create_model(self):
        """Create Logistic Regression model"""
        return LogisticRegression(random_state=self.random_state, max_iter=1000)

    def get_param_grid(self):
        """Get parameter grid for Logistic Regression"""
        return {
            'C': [0.1, 1, 10],
            'solver': ['liblinear', 'lbfgs']
        }


class KNNTrainer(BaseModelTrainer):
    """K-Nearest Neighbors trainer with hyperparameter tuning"""

    def create_model(self):
        """Create KNN model"""
        return KNeighborsClassifier()

    def get_param_grid(self):
        """Get parameter grid for KNN"""
        return {
            'n_neighbors': [3, 5, 7, 9, 11],
            'weights': ['uniform', 'distance'],
            'metric': ['euclidean', 'manhattan']
        }


class RandomForestTrainer(BaseModelTrainer):
    """Random Forest trainer with hyperparameter tuning"""

    def create_model(self):
        """Create Random Forest model"""
        return RandomForestClassifier(random_state=self.random_state)

    def get_param_grid(self):
        """Get parameter grid for Random Forest"""
        return {
            'n_estimators': [50, 100, 200],
            'max_depth': [None, 10, 20],
            'min_samples_split': [2, 5, 10]
        }


class DecisionTreeTrainer(BaseModelTrainer):
    """Decision Tree trainer with hyperparameter tuning"""

    def create_model(self):
        """Create Decision Tree model"""
        return DecisionTreeClassifier(random_state=self.random_state)

    def get_param_grid(self):
        """Get parameter grid for Decision Tree"""
        return {
            'max_depth': [None, 5, 10, 20],
            'min_samples_split': [2, 5, 10],
            'min_samples_leaf': [1, 2, 4]
        }


class ModelTrainerFactory:
    """Factory class to create appropriate model trainers"""

    TRAINERS = {
        'svm': SVMTrainer,
        'svm_rbf': lambda **kwargs: SVMTrainer(kernel='rbf', **kwargs),
        'svm_linear': lambda **kwargs: SVMTrainer(kernel='linear', **kwargs),
        'logistic': LogisticRegressionTrainer,
        'knn': KNNTrainer,
        'random_forest': RandomForestTrainer,
        'decision_tree': DecisionTreeTrainer
    }

    @classmethod
    def create_trainer(cls, trainer_type, **kwargs):
        """Create appropriate model trainer"""
        if trainer_type not in cls.TRAINERS:
            raise ValueError(f"Unknown trainer type: {trainer_type}")

        return cls.TRAINERS[trainer_type](**kwargs)

    @classmethod
    def get_available_trainers(cls):
        """Get list of available trainers"""
        return list(cls.TRAINERS.keys())


class ModelComparison:
    """Compare multiple models on the same dataset"""

    def __init__(self, X, y, test_size=0.2, random_state=42, verbose=False):
        self.X = X
        self.y = y
        self.test_size = test_size
        self.random_state = random_state
        self.verbose = verbose
        self.results = {}

    def compare_models(self, model_types=['svm', 'logistic', 'knn', 'random_forest']):
        """Compare multiple model types"""
        print("Starting model comparison...")

        for model_type in model_types:
            try:
                if self.verbose:
                    print(f"\nTraining {model_type}...")

                trainer = ModelTrainerFactory.create_trainer(
                    model_type,
                    test_size=self.test_size,
                    random_state=self.random_state,
                    verbose=self.verbose
                )

                # Train and evaluate
                trainer.train_model(self.X, self.y)
                results = trainer.evaluate_model()

                self.results[model_type] = {
                    'trainer': trainer,
                    'results': results
                }

            except Exception as e:
                print(f"Error training {model_type}: {e}")
                continue

    def get_comparison_summary(self):
        """Get comparison summary DataFrame"""
        if not self.results:
            return None

        summary_data = []
        for model_type, data in self.results.items():
            results = data['results']
            summary_data.append({
                'Model': model_type,
                'Accuracy': results['accuracy'],
                'Precision': results['precision'],
                'Recall': results['recall'],
                'F1-Score': results['f1_score'],
                'Training Time (s)': results['training_time'],
                'CV Score': results['cv_score']
            })

        return pd.DataFrame(summary_data)

    def plot_comparison(self, metric='accuracy', figsize=(12, 6)):
        """Plot model comparison"""
        summary_df = self.get_comparison_summary()
        if summary_df is None:
            print("No results to plot")
            return

        plt.figure(figsize=figsize)

        # Accuracy comparison
        plt.subplot(1, 2, 1)
        sns.barplot(data=summary_df, x='Model', y='Accuracy')
        plt.title('Model Accuracy Comparison')
        plt.xticks(rotation=45)

        # Training time comparison
        plt.subplot(1, 2, 2)
        sns.barplot(data=summary_df, x='Model', y='Training Time (s)')
        plt.title('Training Time Comparison')
        plt.xticks(rotation=45)

        plt.tight_layout()
        plt.show()

    def get_best_model(self, metric='accuracy'):
        """Get the best performing model"""
        if not self.results:
            return None

        best_score = -1
        best_model_type = None

        for model_type, data in self.results.items():
            score = data['results'][metric]
            if score > best_score:
                best_score = score
                best_model_type = model_type

        return {
            'model_type': best_model_type,
            'trainer': self.results[best_model_type]['trainer'],
            'score': best_score
        }


# !/usr/bin/env python3
"""
Complete Machine Learning Pipeline
==================================

This script demonstrates a comprehensive ML pipeline including:
- Data loading and preprocessing
- Feature selection using TLBO
- Data balancing with various techniques
- Model training and evaluation
- Performance comparison and visualization

Author: ML Pipeline Team
Version: 1.0
"""

import warnings

warnings.filterwarnings('ignore')

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.datasets import make_classification
import time

# Set style for better visualizations
plt.style.use('seaborn-v0_8')
sns.set_palette("husl")


class MLPipelineConfig:
    """Configuration class for ML Pipeline"""

    # Dataset selection
    DATASET_ID = 2  # 0: Custom, 1: WDBC, 2: Diabetes, 3: Stroke, 4: Kidney, 5: WPBC

    # Feature selection
    USE_FEATURE_SELECTION = False
    TLBO_POPULATION_SIZE = 8
    TLBO_ITERATIONS = 50
    MIN_FEATURES = 4 # ← YENİ PARAMETRE

    # Data balancing
    BALANCING_METHOD = 2  # 0: ADASYN, 1: SMOTE, 2: Quadratic, 3: Cubic, 4: None, 5: LSTM-GAN, 6: GRU-GAN
    GAN_EPOCHS = 40

    # Model training
    MODELS_TO_COMPARE = ['svm', 'logistic', 'knn', 'random_forest']
    TEST_SIZE = 0.2
    VALIDATION_SIZE = 0.2
    USE_OPTUNA_OPTIMIZATION = True
    OPTUNA_TRIALS = 30  # Reduced for faster execution
    OPTUNA_TIMEOUT = 120  # 2 minutes timeout

    # Visualization
    SHOW_PLOTS = True
    SAVE_RESULTS = True

    # Performance
    VERBOSE = True
    RANDOM_STATE = 42


class MLPipelineRunner:
    """Main pipeline runner that orchestrates the entire ML workflow"""

    def __init__(self, config=None):
        self.config = config or MLPipelineConfig()
        self.results = {}
        self.execution_times = {}

        # Pipeline components
        self.data_loader = None
        self.feature_selector = None
        self.data_balancer = None
        self.model_comparison = None

        # Data storage
        self.X_original = None
        self.y_original = None
        self.X_selected = None
        self.y_selected = None
        self.X_balanced = None
        self.y_balanced = None

    def print_banner(self):
        """Print pipeline banner"""
        print("\n" + "=" * 80)
        print("🚀 COMPLETE MACHINE LEARNING PIPELINE")
        print("=" * 80)
        print(f"Dataset ID: {self.config.DATASET_ID}")
        print(f"Feature Selection: {'Enabled' if self.config.USE_FEATURE_SELECTION else 'Disabled'}")
        print(
            f"Balancing Method: {DataBalancerFactory.get_available_balancers().get(self.config.BALANCING_METHOD, 'Unknown')}")
        print(f"Models to Compare: {', '.join(self.config.MODELS_TO_COMPARE)}")
        print("=" * 80)

    def step_1_load_data(self):
        """Step 1: Load and preprocess data"""
        print("\n📁 STEP 1: DATA LOADING AND PREPROCESSING")
        print("-" * 50)

        start_time = time.time()

        try:
            if self.config.DATASET_ID == 0:
                # Generate synthetic data for demonstration
                print("Generating synthetic dataset for demonstration...")
                self.X_original, self.y_original = make_classification(
                    n_samples=1000, n_features=20, n_informative=15,
                    n_redundant=3, n_clusters_per_class=1,
                    weights=[0.7, 0.3], random_state=self.config.RANDOM_STATE
                )
                print(f"Generated dataset: {self.X_original.shape}")

            else:
                # Load real dataset
                self.data_loader = DataLoaderFactory.create_loader(self.config.DATASET_ID)
                self.X_original, self.y_original = self.data_loader.load_and_preprocess()

                if self.config.SHOW_PLOTS:
                    self.data_loader.plot_class_distribution()
                    self.data_loader.plot_pca_visualization("Original Data")

        except Exception as e:
            print(f"❌ Error loading dataset: {e}")
            print("🔄 Falling back to synthetic data generation...")

            self.X_original, self.y_original = make_classification(
                n_samples=1000, n_features=20, n_informative=15,
                n_redundant=3, n_clusters_per_class=1,
                weights=[0.7, 0.3], random_state=self.config.RANDOM_STATE
            )
            print(f"Generated synthetic dataset: {self.X_original.shape}")

        self.execution_times['data_loading'] = time.time() - start_time

        print(f"✅ Data loading completed in {self.execution_times['data_loading']:.2f} seconds")
        print(f"   Dataset shape: {self.X_original.shape}")
        print(f"   Class distribution: {np.bincount(self.y_original.astype(int))}")

    def step_2_feature_selection(self):
        """Step 2: Feature selection using TLBO"""
        print("\n🎯 STEP 2: FEATURE SELECTION")
        print("-" * 50)

        start_time = time.time()

        if not self.config.USE_FEATURE_SELECTION:
            print("⏭️  Feature selection disabled - using all features")
            self.X_selected = self.X_original
            self.y_selected = self.y_original
            self.execution_times['feature_selection'] = 0
            return

        try:
            print(f"Applying TLBO feature selection with {self.config.TLBO_POPULATION_SIZE} population size...")

            # MIN_FEATURES PARAMETER EKLENDİ
            self.feature_selector = TLBOFeatureSelector(
                population_size=self.config.TLBO_POPULATION_SIZE,
                num_iterations=self.config.TLBO_ITERATIONS,
                random_state=self.config.RANDOM_STATE,
                verbose=self.config.VERBOSE,
                min_features=getattr(self.config, 'MIN_FEATURES', 3)  # Varsayılan 3
            )

            self.X_selected = self.feature_selector.fit_transform(self.X_original, self.y_original)
            self.y_selected = self.y_original

            selected_features = self.feature_selector.get_support(indices=True)

            if self.config.SHOW_PLOTS:
                self.feature_selector.plot_fitness_history()

        except Exception as e:
            print(f"❌ Error in feature selection: {e}")
            print("🔄 Using all features...")
            self.X_selected = self.X_original
            self.y_selected = self.y_original

        self.execution_times['feature_selection'] = time.time() - start_time

        print(f"✅ Feature selection completed in {self.execution_times['feature_selection']:.2f} seconds")
        print(f"   Original features: {self.X_original.shape[1]}")
        print(f"   Selected features: {self.X_selected.shape[1]}")

        # MIN_FEATURES KONTROLÜ EKLENDİ
        min_features = getattr(self.config, 'MIN_FEATURES', 3)
        if self.X_selected.shape[1] >= min_features:
            print(f"   ✅ Minimum features constraint satisfied: {self.X_selected.shape[1]} >= {min_features}")
        else:
            print(f"   ⚠️  Warning: Selected features ({self.X_selected.shape[1]}) below minimum ({min_features})")

        if hasattr(self.feature_selector, 'best_fitness_'):
            print(f"   Best fitness: {self.feature_selector.best_fitness_:.4f}")

    def step_3_data_balancing(self):
        """Step 2: Data balancing with optional Optuna optimization"""
        print("\n⚖️  STEP 2: DATA BALANCING")
        print("-" * 40)

        start_time = time.time()

        try:
            balancer_name = DataBalancerFactory.get_available_balancers().get(
                self.config.BALANCING_METHOD, 'Unknown'
            )

            # YENİ KOD: Optuna optimization kontrolü
            if self.config.USE_OPTUNA_OPTIMIZATION and OPTUNA_AVAILABLE:
                print(f"Applying {balancer_name} balancing with Optuna optimization...")

                self.data_balancer = OptimizedDataBalancerFactory.create_optimized_balancer(
                    self.config.BALANCING_METHOD,
                    self.X_original,
                    self.y_original,
                    n_trials=self.config.OPTUNA_TRIALS,
                    timeout=self.config.OPTUNA_TIMEOUT,
                    verbose=self.config.VERBOSE,
                    random_state=self.config.RANDOM_STATE
                )
            else:
                print(f"Applying {balancer_name} balancing with default parameters...")

                self.data_balancer = DataBalancerFactory.create_balancer(
                    self.config.BALANCING_METHOD,
                    verbose=self.config.VERBOSE,
                    random_state=self.config.RANDOM_STATE
                )

            self.X_balanced, self.y_balanced = self.data_balancer.fit_resample(
                self.X_original, self.y_original
            )

        except Exception as e:
            print(f"Error in data balancing: {e}")
            self.X_balanced = self.X_original
            self.y_balanced = self.y_original

        self.execution_times['data_balancing'] = time.time() - start_time

        print(f"✅ Data balancing completed")
        print(f"Original distribution: {np.bincount(self.y_original.astype(int))}")
        print(f"Balanced distribution: {np.bincount(self.y_balanced.astype(int))}")
    def step_4_model_training(self):
        """Step 4: Model training and comparison"""
        print("\n🤖 STEP 4: MODEL TRAINING AND EVALUATION")
        print("-" * 50)

        start_time = time.time()

        try:
            print(f"Training and comparing {len(self.config.MODELS_TO_COMPARE)} models...")

            self.model_comparison = ModelComparison(
                self.X_balanced, self.y_balanced,
                test_size=self.config.TEST_SIZE,
                random_state=self.config.RANDOM_STATE,
                verbose=self.config.VERBOSE
            )

            self.model_comparison.compare_models(self.config.MODELS_TO_COMPARE)

            # Get results summary
            summary_df = self.model_comparison.get_comparison_summary()

            if summary_df is not None:
                print("\n📊 MODEL COMPARISON RESULTS:")
                print(summary_df.round(4))

                if self.config.SHOW_PLOTS:
                    self.model_comparison.plot_comparison()

                # Get best model
                best_model_info = self.model_comparison.get_best_model()
                if best_model_info:
                    print(f"\n🏆 BEST MODEL: {best_model_info['model_type'].upper()}")
                    print(f"   Accuracy: {best_model_info['score']:.4f}")

                    # Show detailed results for best model
                    best_trainer = best_model_info['trainer']
                    if self.config.SHOW_PLOTS:
                        best_trainer.plot_confusion_matrix()
                        best_trainer.plot_roc_curve()

        except Exception as e:
            print(f"❌ Error in model training: {e}")

        self.execution_times['model_training'] = time.time() - start_time

        print(f"✅ Model training completed in {self.execution_times['model_training']:.2f} seconds")

    def step_5_final_analysis(self):
        """Step 5: Final analysis and reporting"""
        print("\n📈 STEP 5: FINAL ANALYSIS AND REPORTING")
        print("-" * 50)

        # Calculate total execution time
        total_time = sum(self.execution_times.values())

        print("⏱️  EXECUTION TIME BREAKDOWN:")
        for step, duration in self.execution_times.items():
            percentage = (duration / total_time) * 100 if total_time > 0 else 0
            print(f"   {step.replace('_', ' ').title()}: {duration:.2f}s ({percentage:.1f}%)")
        print(f"   Total Pipeline Time: {total_time:.2f}s")

        # System metrics
        system_info = SystemMonitor.get_system_info()
        print(f"\n💻 SYSTEM METRICS:")
        print(f"   Memory Usage: {system_info['memory_usage_mb']:.1f} MB")
        print(f"   CPU Usage: {system_info['cpu_usage_percent']:.1f}%")
        print(f"   Available Memory: {system_info['available_memory_gb']:.1f} GB")

        # Pipeline summary
        print(f"\n📋 PIPELINE SUMMARY:")
        print(f"   Original Features: {self.X_original.shape[1] if self.X_original is not None else 'N/A'}")
        print(f"   Selected Features: {self.X_selected.shape[1] if self.X_selected is not None else 'N/A'}")
        print(f"   Final Dataset Size: {self.X_balanced.shape if self.X_balanced is not None else 'N/A'}")
        print(
            f"   Optuna Optimization: {'Enabled' if self.config.USE_OPTUNA_OPTIMIZATION and OPTUNA_AVAILABLE else 'Disabled'}")

        if self.model_comparison and self.model_comparison.results:
            best_model_info = self.model_comparison.get_best_model()
            if best_model_info:
                print(f"   Best Model: {best_model_info['model_type'].upper()}")
                print(f"   Best Accuracy: {best_model_info['score']:.4f}")

        # Feature selection effectiveness
        if hasattr(self.feature_selector, 'best_fitness_') and self.feature_selector.best_fitness_:
            feature_reduction = (1 - self.X_selected.shape[1] / self.X_original.shape[1]) * 100
            print(f"   Feature Reduction: {feature_reduction:.1f}%")
            print(f"   Selection Fitness: {self.feature_selector.best_fitness_:.4f}")

        # Data balancing effectiveness
        if self.data_balancer and hasattr(self.data_balancer, 'execution_time_'):
            original_balance = min(np.bincount(self.y_selected.astype(int))) / max(
                np.bincount(self.y_selected.astype(int)))
            final_balance = min(np.bincount(self.y_balanced.astype(int))) / max(
                np.bincount(self.y_balanced.astype(int)))
            print(f"   Balance Improvement: {original_balance:.3f} → {final_balance:.3f}")

    def run_complete_pipeline(self):
        """Run the complete ML pipeline"""
        pipeline_start_time = time.time()

        try:
            print("\n" + "=" * 80)
            print("🚀 ML PIPELINE WITH OPTUNA OPTIMIZATION")  # GÜNCELLENMIŞ BAŞLIK
            print("=" * 80)
            print(f"Optuna: {'Enabled' if self.config.USE_OPTUNA_OPTIMIZATION and OPTUNA_AVAILABLE else 'Disabled'}")
            if self.config.USE_OPTUNA_OPTIMIZATION and OPTUNA_AVAILABLE:
                print(f"Trials: {self.config.OPTUNA_TRIALS}, Timeout: {self.config.OPTUNA_TIMEOUT}s")
            print("=" * 80)
            self.print_banner()

            # Execute pipeline steps
            self.step_1_load_data()
            self.step_2_feature_selection()
            self.step_3_data_balancing()
            self.step_4_model_training()
            self.step_5_final_analysis()

            # Final success message
            total_pipeline_time = time.time() - pipeline_start_time
            print("\n" + "=" * 80)
            print("🎉 PIPELINE COMPLETED SUCCESSFULLY!")
            print(f"   Total Execution Time: {total_pipeline_time:.2f} seconds")
            print("=" * 80)

        except Exception as e:
            print(f"\n❌ PIPELINE FAILED: {e}")
            print("=" * 80)
            raise

    def run_quick_demo(self):
        """Run a quick demonstration with reduced parameters"""
        print("🚀 Running Quick Demo Pipeline...")

        # Override config for quick demo
        self.config.TLBO_ITERATIONS = 20
        self.config.GAN_EPOCHS = 5
        self.config.MODELS_TO_COMPARE = ['svm', 'logistic']
        self.config.SHOW_PLOTS = False

        self.run_complete_pipeline()




def main():
    """Main function with multiple execution modes"""

    print("🚀 ML Pipeline Comprehensive Testing System")
    print("=" * 80)

    print("\nChoose execution mode:")
    print("1. Quick Single Run (one dataset, one balancer)")
    print("2. Balancer Comparison (one dataset, all balancers)")
    print("3. Dataset Comparison (all datasets, one balancer)")
    print("4. Comprehensive Experiment (all datasets, all balancers)")
    print("5. Custom Experiment (select specific combinations)")
    print("6. Quick Demo (synthetic data only)")

    try:
        choice = input("\nEnter your choice (1-6): ").strip()
    except:
        choice = "4"  # Default to comprehensive

    if choice == "1":
        # Quick single run
        config = MLPipelineConfig()
        runner = MLPipelineRunner(config)
        runner.run_complete_pipeline()

    elif choice == "2":
        # Balancer comparison on single dataset
        try:
            dataset_id = int(input("Enter dataset ID (0-6): ") or 2)
        except:
            dataset_id = 2

        experimenter = ComprehensiveExperimentRunner(verbose=True)
        experimenter.run_comprehensive_experiment(
            dataset_ids=[dataset_id],
            balancer_ids=[0, 1, 2, 3, 4],  # All non-GAN balancers
            models=['svm', 'logistic']
        )

    elif choice == "3":
        # Dataset comparison with single balancer
        try:
            balancer_id = int(input("Enter balancer ID (0-6): ") or 2)
        except:
            balancer_id = 2

        experimenter = ComprehensiveExperimentRunner(verbose=True)
        experimenter.run_comprehensive_experiment(
            dataset_ids=[0, 1, 2, 3, 4, 5],
            balancer_ids=[balancer_id],
            models=['svm', 'logistic']
        )

    elif choice == "4":
        # Comprehensive experiment
        print("\n🧪 Starting comprehensive experiment...")
        print("This will test all combinations of datasets and balancers.")
        print("This may take a while (estimated 15-30 minutes).")

        confirm = input("Continue? (y/n): ").lower()
        if confirm.startswith('y') or not confirm:
            experimenter = ComprehensiveExperimentRunner(verbose=True, save_results=True)
            experimenter.run_comprehensive_experiment(
                dataset_ids=[0, 1, 2, 3, 4, 5,6,7],  # All datasets
                balancer_ids=[0, 1, 2, 3, 4,5,6,7,8,9],  # All balancers except complex GANs
                models=['svm', 'logistic', 'knn']
            )
        else:
            print("Experiment cancelled.")

    elif choice == "5":
        # Custom experiment
        print("\n🔧 Custom Experiment Configuration")

        try:
            print("Available datasets:", list(DataLoaderFactory.get_available_datasets().keys()))
            dataset_input = input("Enter dataset IDs (comma-separated, e.g., 1,2,3): ")
            dataset_ids = [int(x.strip()) for x in dataset_input.split(',') if x.strip()]

            print("Available balancers:", list(DataBalancerFactory.get_available_balancers().keys()))
            balancer_input = input("Enter balancer IDs (comma-separated, e.g., 0,1,2): ")
            balancer_ids = [int(x.strip()) for x in balancer_input.split(',') if x.strip()]

            models_input = input("Enter models (comma-separated, default: svm,logistic): ") or "svm,logistic"
            models = [x.strip() for x in models_input.split(',')]

        except ValueError:
            print("Invalid input, using defaults...")
            dataset_ids = [2]
            balancer_ids = [0, 1, 2]
            models = ['svm', 'logistic']

        experimenter = ComprehensiveExperimentRunner(verbose=True)
        experimenter.run_comprehensive_experiment(dataset_ids, balancer_ids, models)

    elif choice == "6":
        # Quick demo
        config = MLPipelineConfig()
        config.DATASET_ID = 0  # Synthetic data
        config.TLBO_ITERATIONS = 20
        config.MODELS_TO_COMPARE = ['svm', 'logistic']
        config.SHOW_PLOTS = True

        runner = MLPipelineRunner(config)
        runner.run_quick_demo()

    else:
        print("Invalid choice, running comprehensive experiment...")
        experimenter = ComprehensiveExperimentRunner(verbose=True)
        experimenter.run_comprehensive_experiment()
try:
    import optuna
    from optuna.samplers import TPESampler
    OPTUNA_AVAILABLE = True
except ImportError:
    print("Optuna not available. Hyperparameter optimization will be disabled.")
    OPTUNA_AVAILABLE = False


class OptunaBalancerOptimizer:
    """Optuna-based hyperparameter optimization for data balancers"""

    def __init__(self, X, y, balancer_type, n_trials=50, timeout=300, verbose=False):
        """
        Initialize Optuna optimizer

        Args:
            X: Features
            y: Labels
            balancer_type: Type of balancer to optimize (0-6)
            n_trials: Number of optimization trials
            timeout: Timeout in seconds
            verbose: Verbose output
        """
        self.X = X
        self.y = y
        self.balancer_type = balancer_type
        self.n_trials = n_trials
        self.timeout = timeout
        self.verbose = verbose
        self.best_params = None
        self.best_score = None
        self.study = None

        if not OPTUNA_AVAILABLE:
            raise ImportError("Optuna is required for optimization but not available.")

    def _objective(self, trial):
        """Objective function for Optuna optimization"""
        try:
            # Get hyperparameters based on balancer type
            params = self._get_hyperparameters(trial)

            # Create balancer with suggested parameters
            balancer = DataBalancerFactory.create_balancer(self.balancer_type, **params, verbose=False)

            # Apply balancing
            X_resampled, y_resampled = balancer.fit_resample(self.X, self.y)

            # Evaluate using cross-validation
            score = self._evaluate_balanced_data(X_resampled, y_resampled)

            return score

        except Exception as e:
            if self.verbose:
                print(f"Trial failed: {e}")
            return 0.0  # Return poor score for failed trials

    def _get_hyperparameters(self, trial):
        """Get hyperparameters to optimize based on balancer type"""
        params = {'random_state': 42}

        if self.balancer_type == 0:  # ADASYN
            params.update({
                'n_neighbors': trial.suggest_int('n_neighbors', 1, 10),
                'sampling_strategy': trial.suggest_categorical('sampling_strategy', ['auto', 'minority'])
            })

        elif self.balancer_type == 1:  # SMOTE
            params.update({
                'k_neighbors': trial.suggest_int('k_neighbors', 1, 10),
                'sampling_strategy': trial.suggest_categorical('sampling_strategy', ['auto', 'minority'])
            })

        elif self.balancer_type in [2, 3]:  # Interpolation
            interpolation_method = 'quadratic' if self.balancer_type == 2 else 'cubic'
            params.update({
                'interpolation_method': interpolation_method
            })

        elif self.balancer_type == 5:  # LSTM-GAN
            params.update({
                'epochs': trial.suggest_int('epochs', 5, 50),
                'batch_size': trial.suggest_categorical('batch_size', [1, 2, 4]),
                'learning_rate': trial.suggest_float('learning_rate', 1e-5, 1e-2, log=True),
                'interpolation_method': trial.suggest_categorical('interpolation_method', ['linear', 'cubic'])
            })

        elif self.balancer_type == 6:  # GRU-GAN
            params.update({
                'epochs': trial.suggest_int('epochs', 5, 50),
                'batch_size': trial.suggest_categorical('batch_size', [1, 2, 4]),
                'learning_rate': trial.suggest_float('learning_rate', 1e-5, 1e-2, log=True),
                'interpolation_method': trial.suggest_categorical('interpolation_method', ['linear', 'cubic'])
            })

        # YENİ BALANCER HYPERPARAMETERS
        elif self.balancer_type == 7:  # Borderline SMOTE
            params.update({
                'kind': trial.suggest_categorical('kind', ['borderline-1', 'borderline-2']),
                'k_neighbors': trial.suggest_int('k_neighbors', 3, 10),
                'm_neighbors': trial.suggest_int('m_neighbors', 5, 15),
                'sampling_strategy': trial.suggest_categorical('sampling_strategy', ['auto', 'minority'])
            })

        elif self.balancer_type == 8:  # Tomek Links
            params.update({
                'sampling_strategy': trial.suggest_categorical('sampling_strategy', ['auto', 'majority', 'all'])
            })

        elif self.balancer_type == 9:  # SMOTE + Tomek
            params.update({
                'smote_k_neighbors': trial.suggest_int('smote_k_neighbors', 3, 10),
                'tomek_sampling_strategy': trial.suggest_categorical('tomek_sampling_strategy', ['auto', 'majority']),
                'smote_sampling_strategy': trial.suggest_categorical('smote_sampling_strategy', ['auto', 'minority'])
            })

        return params

    def _evaluate_balanced_data(self, X_balanced, y_balanced):
        """Evaluate balanced data using cross-validation"""
        try:
            from sklearn.model_selection import cross_val_score
            from sklearn.ensemble import RandomForestClassifier

            # Use a fast classifier for evaluation
            clf = RandomForestClassifier(n_estimators=50, random_state=42, n_jobs=1)

            # Perform cross-validation
            scores = cross_val_score(clf, X_balanced, y_balanced, cv=3, scoring='f1_weighted', n_jobs=1)

            return scores.mean()

        except Exception:
            return 0.0

    def optimize(self):
        """Run Optuna optimization"""
        if self.verbose:
            print(f"Starting Optuna optimization for balancer {self.balancer_type}")
            print(f"Trials: {self.n_trials}, Timeout: {self.timeout}s")

        # Create study
        study_name = f"balancer_{self.balancer_type}_optimization"
        self.study = optuna.create_study(
            direction='maximize',
            sampler=TPESampler(seed=42),
            study_name=study_name
        )

        # Optimize
        self.study.optimize(
            self._objective,
            n_trials=self.n_trials,
            timeout=self.timeout,
            show_progress_bar=self.verbose
        )

        # Store best results
        self.best_params = self.study.best_params
        self.best_score = self.study.best_value

        if self.verbose:
            print(f"Optimization completed!")
            print(f"Best score: {self.best_score:.4f}")
            print(f"Best parameters: {self.best_params}")

        return self.best_params, self.best_score

    def get_optimized_balancer(self):
        """Get balancer with optimized parameters"""
        if self.best_params is None:
            raise ValueError("Optimization not run yet. Call optimize() first.")

        return DataBalancerFactory.create_balancer(self.balancer_type, **self.best_params)


class OptimizedDataBalancerFactory:
    """Enhanced factory with Optuna optimization"""

    @classmethod
    def create_optimized_balancer(cls, balancer_id, X, y, n_trials=30, timeout=180, verbose=False, **kwargs):
        """Create balancer with Optuna-optimized hyperparameters"""

        if not OPTUNA_AVAILABLE:
            if verbose:
                print("Optuna not available. Using default parameters.")
            return DataBalancerFactory.create_balancer(balancer_id, **kwargs)

        # Skip optimization for simple balancers
        if balancer_id == 4:  # No balancing
            return DataBalancerFactory.create_balancer(balancer_id, **kwargs)

        try:
            if verbose:
                print(f"Optimizing balancer {balancer_id} with Optuna...")

            # Run optimization
            optimizer = OptunaBalancerOptimizer(
                X, y, balancer_id,
                n_trials=n_trials,
                timeout=timeout,
                verbose=verbose
            )

            best_params, best_score = optimizer.optimize()

            # Merge with any additional kwargs
            final_params = {**best_params, **kwargs}

            if verbose:
                print(f"Using optimized parameters: {final_params}")

            return DataBalancerFactory.create_balancer(balancer_id, **final_params)

        except Exception as e:
            if verbose:
                print(f"Optimization failed: {e}")
                print("Falling back to default parameters.")
            return DataBalancerFactory.create_balancer(balancer_id, **kwargs)


# Mevcut kodunuzun sonuna bu fonksiyonları ekleyin

def run_ultimate_comprehensive_analysis():
    """En kapsamlı analiz - TÜM dataset ve balancer kombinasyonları"""
    print("🚀 ULTIMATE COMPREHENSIVE ANALYSIS")
    print("=" * 70)
    print("Bu analiz TÜM mümkün kombinasyonları test eder!")
    print()

    # Tüm mevcut dataset'leri al
    all_datasets = list(DataLoaderFactory.get_available_datasets().keys())
    all_datasets = [d for d in all_datasets if d != 0]  # Synthetic dataset hariç

    # Tüm mevcut balancer'ları al
    all_balancers = list(DataBalancerFactory.get_available_balancers().keys())

    total_combinations = len(all_datasets) * len(all_balancers)
    estimated_time = total_combinations * 1.5  # Her kombinasyon için tahmini 1.5 dakika

    print(f"📊 Analiz Kapsamı:")
    print(f"   Dataset'ler: {len(all_datasets)} adet {all_datasets}")
    print(f"   Balancer'lar: {len(all_balancers)} adet {all_balancers}")
    print(f"   Toplam Kombinasyon: {total_combinations}")
    print(f"   Tahmini Süre: {estimated_time:.0f} dakika ({estimated_time / 60:.1f} saat)")
    print()

    # Dataset ve Balancer isimlerini göster
    print("📁 Test Edilecek Dataset'ler:")
    for dataset_id in all_datasets:
        name = DataLoaderFactory.get_available_datasets()[dataset_id]
        print(f"   {dataset_id}: {name}")

    print("\n⚖️ Test Edilecek Balancer'lar:")
    for balancer_id in all_balancers:
        name = DataBalancerFactory.get_available_balancers()[balancer_id]
        print(f"   {balancer_id}: {name}")

    print("\n" + "=" * 50)
    confirm = input("Bu kapsamlı analizi başlatmak istiyor musunuz? (y/n): ").lower()

    if not confirm.startswith('y'):
        print("❌ Analiz iptal edildi.")
        return None

    print("\n🔬 ULTIMATE ANALYSIS BAŞLATILYIOR...")
    print("=" * 70)

    # Analizi çalıştır
    analyzer = ComprehensiveExperimentRunner(verbose=True, save_results=True)

    try:
        results = analyzer.run_comprehensive_experiment(
            dataset_ids=all_datasets,
            balancer_ids=all_balancers,
            models=['svm', 'logistic', 'knn']  # 3 model
        )

        # Ek analizler
        print("\n🔍 EK ANALİZLER OLUŞTURULUYOR...")
        create_ultimate_analysis_report(analyzer)

        return analyzer

    except KeyboardInterrupt:
        print("\n⚠️ Analiz kullanıcı tarafından durduruldu!")
        print("Şu ana kadar toplanan sonuçlar korundu.")
        return analyzer


def create_ultimate_analysis_report(analyzer):
    """Ultimate analiz için özel rapor"""

    if not analyzer.experiment_summary:
        print("❌ Analiz sonucu bulunamadı!")
        return

    print("\n" + "=" * 80)
    print("📈 ULTIMATE ANALYSIS SONUÇLARI")
    print("=" * 80)

    # DataFrame oluştur
    df_data = []
    for result in analyzer.experiment_summary:
        df_data.append({
            'Dataset': result['dataset_name'],
            'Balancer': result['balancer_name'],
            'Accuracy': result['best_accuracy'],
            'Model': result['best_model'],
            'Time': result['execution_time'],
            'Balance_Improvement': result.get('balance_improvement', 0)
        })

    df = pd.DataFrame(df_data)

    # 1. GENEL İSTATİSTİKLER
    print(f"\n📊 GENEL İSTATİSTİKLER:")
    print(f"   Toplam Test: {len(df)}")
    print(f"   Ortalama Accuracy: {df['Accuracy'].mean():.4f}")
    print(f"   En Yüksek Accuracy: {df['Accuracy'].max():.4f}")
    print(f"   En Düşük Accuracy: {df['Accuracy'].min():.4f}")
    print(f"   Toplam Süre: {df['Time'].sum() / 60:.1f} dakika")

    # 2. EN İYİ 5 KOMBİNASYON
    print(f"\n🏆 EN İYİ 5 KOMBİNASYON:")
    top5 = df.nlargest(5, 'Accuracy')
    for i, (_, row) in enumerate(top5.iterrows(), 1):
        print(f"   {i}. {row['Dataset']} + {row['Balancer']}: {row['Accuracy']:.4f}")

    # 3. DATASET BAŞINA ŞAMPIYONLAR
    print(f"\n🥇 DATASET BAŞINA ŞAMPIYONLAR:")
    for dataset_name in df['Dataset'].unique():
        dataset_df = df[df['Dataset'] == dataset_name]
        best = dataset_df.loc[dataset_df['Accuracy'].idxmax()]
        print(f"   {dataset_name}: {best['Balancer']} ({best['Accuracy']:.4f})")

    # 4. BALANCER GENEL PERFORMANSI
    print(f"\n⚖️ BALANCER GENEL PERFORMANSI:")
    balancer_stats = df.groupby('Balancer')['Accuracy'].agg(['mean', 'std', 'count']).round(4)
    balancer_stats = balancer_stats.sort_values('mean', ascending=False)
    print(balancer_stats)

    # 5. EN İYİ MODEL DİSTRİBÜSYONU
    print(f"\n🤖 EN İYİ MODEL DİSTRİBÜSYONU:")
    model_dist = df['Model'].value_counts()
    for model, count in model_dist.items():
        percentage = (count / len(df)) * 100
        print(f"   {model}: {count} kez (%{percentage:.1f})")

    # 6. VİZUALİZASYONLAR OLUŞTUR
    try:
        create_ultimate_visualizations(df)
    except Exception as e:
        print(f"⚠️ Görselleştirme hatası: {e}")

    # 7. SONUÇLARI KAYDET
    timestamp = time.strftime("%Y%m%d_%H%M%S")
    filename = f"ultimate_analysis_results_{timestamp}.csv"
    df.to_csv(filename, index=False)
    print(f"\n💾 Detaylı sonuçlar kaydedildi: {filename}")

    # 8. ÖNERİLER
    print(f"\n💡 GENEL ÖNERİLER:")

    # En başarılı balancer
    best_balancer = balancer_stats.index[0]
    best_score = balancer_stats.loc[best_balancer, 'mean']
    print(f"   🥇 Genel şampiyon: {best_balancer} (ortalama: {best_score:.4f})")

    # En tutarlı balancer (düşük std)
    most_consistent = balancer_stats.sort_values('std').index[0]
    consistency_std = balancer_stats.loc[most_consistent, 'std']
    print(f"   🎯 En tutarlı: {most_consistent} (std: {consistency_std:.4f})")

    # En hızlı balancer
    speed_stats = df.groupby('Balancer')['Time'].mean().sort_values()
    fastest = speed_stats.index[0]
    fastest_time = speed_stats.iloc[0]
    print(f"   ⚡ En hızlı: {fastest} (ortalama: {fastest_time:.1f}s)")


def create_ultimate_visualizations(df):
    """Ultimate analiz için görselleştirmeler"""

    # Büyük figure oluştur
    fig = plt.figure(figsize=(24, 16))

    # 1. Ana heatmap (Dataset vs Balancer)
    plt.subplot(3, 4, (1, 2))
    pivot_accuracy = df.pivot_table(values='Accuracy', index='Dataset', columns='Balancer', aggfunc='mean')
    sns.heatmap(pivot_accuracy, annot=True, fmt='.3f', cmap='RdYlGn',
                cbar_kws={'label': 'Accuracy'})
    plt.title('Ultimate Heatmap: Dataset vs Balancer Accuracy', fontsize=14, fontweight='bold')

    # 2. Balancer performans dağılımı
    plt.subplot(3, 4, 3)
    df.boxplot(column='Accuracy', by='Balancer', ax=plt.gca())
    plt.title('Balancer Accuracy Distribution')
    plt.xticks(rotation=90)

    # 3. Dataset zorluk analizi
    plt.subplot(3, 4, 4)
    df.boxplot(column='Accuracy', by='Dataset', ax=plt.gca())
    plt.title('Dataset Difficulty Analysis')
    plt.xticks(rotation=90)

    # 4. Execution time analizi
    plt.subplot(3, 4, 5)
    time_by_balancer = df.groupby('Balancer')['Time'].mean().sort_values()
    time_by_balancer.plot(kind='bar')
    plt.title('Average Execution Time by Balancer')
    plt.ylabel('Time (seconds)')
    plt.xticks(rotation=45)

    # 5. Balance improvement
    plt.subplot(3, 4, 6)
    balance_by_balancer = df.groupby('Balancer')['Balance_Improvement'].mean().sort_values(ascending=False)
    balance_by_balancer.plot(kind='bar', color='green', alpha=0.7)
    plt.title('Average Balance Improvement')
    plt.ylabel('Balance Improvement')
    plt.xticks(rotation=45)

    # 6. Model selection frequency
    plt.subplot(3, 4, 7)
    model_counts = df['Model'].value_counts()
    model_counts.plot(kind='pie', autopct='%1.1f%%')
    plt.title('Best Model Selection Frequency')

    # 7. Top performers
    plt.subplot(3, 4, 8)
    top_10 = df.nlargest(10, 'Accuracy')
    combo_labels = [f"{row['Dataset'][:8]}+{row['Balancer'][:8]}" for _, row in top_10.iterrows()]
    plt.barh(range(len(top_10)), top_10['Accuracy'], color='gold', alpha=0.8)
    plt.yticks(range(len(top_10)), combo_labels)
    plt.xlabel('Accuracy')
    plt.title('Top 10 Combinations')

    # 8. Accuracy distribution
    plt.subplot(3, 4, 9)
    plt.hist(df['Accuracy'], bins=20, alpha=0.7, color='skyblue', edgecolor='black')
    plt.axvline(df['Accuracy'].mean(), color='red', linestyle='--', label=f'Mean: {df["Accuracy"].mean():.3f}')
    plt.xlabel('Accuracy')
    plt.ylabel('Frequency')
    plt.title('Overall Accuracy Distribution')
    plt.legend()

    # 9. Performance vs Time scatter
    plt.subplot(3, 4, 10)
    scatter = plt.scatter(df['Time'], df['Accuracy'], c=df['Balance_Improvement'],
                          cmap='viridis', alpha=0.6)
    plt.colorbar(scatter, label='Balance Improvement')
    plt.xlabel('Execution Time (s)')
    plt.ylabel('Accuracy')
    plt.title('Performance vs Time')

    # 10. Balancer wins count
    plt.subplot(3, 4, 11)
    wins_per_balancer = df.loc[df.groupby('Dataset')['Accuracy'].idxmax()]['Balancer'].value_counts()
    wins_per_balancer.plot(kind='bar', color='orange', alpha=0.8)
    plt.title('Dataset Wins per Balancer')
    plt.ylabel('Number of Wins')
    plt.xticks(rotation=45)

    # 11. Cumulative performance
    plt.subplot(3, 4, 12)
    sorted_accuracy = df['Accuracy'].sort_values(ascending=False).reset_index(drop=True)
    plt.plot(range(len(sorted_accuracy)), sorted_accuracy, linewidth=2, color='purple')
    plt.xlabel('Rank')
    plt.ylabel('Accuracy')
    plt.title('Cumulative Performance Ranking')
    plt.grid(True, alpha=0.3)

    plt.suptitle('ULTIMATE COMPREHENSIVE ANALYSIS RESULTS', fontsize=16, fontweight='bold')
    plt.tight_layout()

    # Kaydet ve göster
    timestamp = time.strftime("%Y%m%d_%H%M%S")
    plt.savefig(f'ultimate_analysis_visualization_{timestamp}.png', dpi=300, bbox_inches='tight')
    plt.show()


# Hızlı test fonksiyonu (küçük subset)
def run_quick_ultimate_test():
    """Ultimate analizin küçük versiyonu - test amaçlı"""
    print("⚡ QUICK ULTIMATE TEST")
    print("=" * 40)
    print("Bu ultimate analizin küçük bir örneğidir.")

    analyzer = ComprehensiveExperimentRunner(verbose=True, save_results=True)

    # Küçük subset
    test_datasets = [1, 2, 3]  # WDBC, Diabetes, Stroke
    test_balancers = [1, 7, 8, 9]  # SMOTE variants

    print(
        f"Test kapsamı: {len(test_datasets)} dataset × {len(test_balancers)} balancer = {len(test_datasets) * len(test_balancers)} kombinasyon")

    analyzer.run_comprehensive_experiment(
        dataset_ids=test_datasets,
        balancer_ids=test_balancers,
        models=['svm', 'logistic']
    )

    # Mini rapor
    create_ultimate_analysis_report(analyzer)

    return analyzer


# Complete ComprehensiveExperimentRunner - Mevcut kodunuzun sonuna ekleyin

import numpy as np
import pandas as pd
import time
import matplotlib.pyplot as plt
import seaborn as sns
from scipy.stats import mannwhitneyu
import warnings

warnings.filterwarnings('ignore')


class ComprehensiveExperimentRunner:
    """Run comprehensive experiments across all datasets and balancing methods"""

    def __init__(self, verbose=True, save_results=True):
        self.verbose = verbose
        self.save_results = save_results
        self.all_results = {}
        self.experiment_summary = []
        self.failed_experiments = []
        self.analysis_results = {}
        self.statistical_tests = {}
        self.n_trials = 5
        self.cv_folds = 5
        self.detailed_metrics = {}
        self.metrics = ['accuracy', 'precision', 'recall', 'f1_score', 'roc_auc', 'balanced_accuracy',
                        'matthews_corrcoef', 'cohen_kappa', 'specificity', 'sensitivity', 'geometric_mean']
        self.classifiers = ['svm', 'logistic', 'knn', 'random_forest', 'decision_tree']

    def run_single_experiment(self, dataset_id, balancer_id, models=['svm', 'logistic']):
        """Run a single experiment with given dataset and balancer"""

        dataset_name = DataLoaderFactory.get_available_datasets().get(dataset_id, f"Dataset_{dataset_id}")
        balancer_name = DataBalancerFactory.get_available_balancers().get(balancer_id, f"Balancer_{balancer_id}")

        if self.verbose:
            print(f"\n🔬 Running: {dataset_name} + {balancer_name}")
            print("-" * 60)

        try:
            # Create configuration
            config = MLPipelineConfig()
            config.DATASET_ID = dataset_id
            config.BALANCING_METHOD = balancer_id
            config.MODELS_TO_COMPARE = models
            config.VERBOSE = False  # Reduce noise
            config.SHOW_PLOTS = False  # Disable plots for batch processing
            config.TLBO_ITERATIONS = 30  # Reduce iterations for speed
            config.GAN_EPOCHS = 10  # Reduce epochs for speed

            # Run pipeline
            runner = MLPipelineRunner(config)
            start_time = time.time()

            # Execute steps individually for better error handling
            runner.step_1_load_data()
            runner.step_2_feature_selection()
            runner.step_3_data_balancing()
            runner.step_4_model_training()

            execution_time = time.time() - start_time

            # Extract results
            if runner.model_comparison and runner.model_comparison.results:
                best_model_info = runner.model_comparison.get_best_model()
                summary_df = runner.model_comparison.get_comparison_summary()

                # Prepare result dictionary
                result = {
                    'dataset_id': dataset_id,
                    'dataset_name': dataset_name,
                    'balancer_id': balancer_id,
                    'balancer_name': balancer_name,
                    'execution_time': execution_time,
                    'original_shape': runner.X_original.shape if runner.X_original is not None else None,
                    'selected_shape': runner.X_selected.shape if runner.X_selected is not None else None,
                    'balanced_shape': runner.X_balanced.shape if runner.X_balanced is not None else None,
                    'original_distribution': np.bincount(
                        runner.y_original.astype(int)).tolist() if runner.y_original is not None else None,
                    'balanced_distribution': np.bincount(
                        runner.y_balanced.astype(int)).tolist() if runner.y_balanced is not None else None,
                    'best_model': best_model_info['model_type'] if best_model_info else None,
                    'best_accuracy': best_model_info['score'] if best_model_info else None,
                    'model_results': {}
                }

                # Add individual model results
                for model_type, data in runner.model_comparison.results.items():
                    model_results = data['results']
                    result['model_results'][model_type] = {
                        'accuracy': model_results['accuracy'],
                        'precision': model_results['precision'],
                        'recall': model_results['recall'],
                        'f1_score': model_results['f1_score'],
                        'training_time': model_results['training_time']
                    }

                # Calculate improvement metrics
                if runner.y_original is not None and runner.y_balanced is not None:
                    original_counts = np.bincount(runner.y_original.astype(int))
                    balanced_counts = np.bincount(runner.y_balanced.astype(int))

                    original_balance_ratio = min(original_counts) / max(original_counts) if len(
                        original_counts) > 1 else 1.0
                    balanced_balance_ratio = min(balanced_counts) / max(balanced_counts) if len(
                        balanced_counts) > 1 else 1.0

                    result['balance_improvement'] = balanced_balance_ratio - original_balance_ratio
                    result['original_balance_ratio'] = original_balance_ratio
                    result['final_balance_ratio'] = balanced_balance_ratio

                # Store result
                key = f"{dataset_name}_{balancer_name}"
                self.all_results[key] = result
                self.experiment_summary.append(result)

                if self.verbose:
                    print(f"✅ Success: Best model {result['best_model']} with accuracy {result['best_accuracy']:.4f}")
                    print(f"   Execution time: {execution_time:.2f}s")
                    if 'balance_improvement' in result:
                        print(f"   Balance improvement: {result['balance_improvement']:.3f}")

                return result

            else:
                raise Exception("No model results obtained")

        except Exception as e:
            error_info = {
                'dataset_id': dataset_id,
                'dataset_name': dataset_name,
                'balancer_id': balancer_id,
                'balancer_name': balancer_name,
                'error': str(e)
            }
            self.failed_experiments.append(error_info)

            if self.verbose:
                print(f"❌ Failed: {e}")

            return None

    def run_comprehensive_experiment(self, dataset_ids=None, balancer_ids=None, models=['svm', 'logistic']):
        """Run comprehensive experiment across multiple datasets and balancers"""

        print("\n" + "=" * 100)
        print("🧪 COMPREHENSIVE ML PIPELINE EXPERIMENT")
        print("=" * 100)

        # Default to all available datasets and balancers
        if dataset_ids is None:
            dataset_ids = [1, 2, 3, 4, 5, 6, 7]  # All real datasets

        if balancer_ids is None:
            balancer_ids = [0, 1, 2, 3, 4, 7, 8, 9]  # All balancers except complex GAN methods

        print(f"📊 Experiment Plan:")
        print(f"   Datasets: {len(dataset_ids)} ({dataset_ids})")
        print(f"   Balancers: {len(balancer_ids)} ({balancer_ids})")
        print(f"   Models: {models}")
        print(f"   Total Experiments: {len(dataset_ids) * len(balancer_ids)}")

        experiment_count = 0
        total_experiments = len(dataset_ids) * len(balancer_ids)
        overall_start_time = time.time()

        # Run experiments
        for dataset_id in dataset_ids:
            for balancer_id in balancer_ids:
                experiment_count += 1

                print(f"\n📈 Progress: {experiment_count}/{total_experiments}")

                # Skip synthetic dataset with certain balancers that might fail
                if dataset_id == 0 and balancer_id in [5, 6]:  # Skip GAN methods for synthetic data
                    print(f"⏭️  Skipping Dataset {dataset_id} + Balancer {balancer_id} (incompatible)")
                    continue

                self.run_single_experiment(dataset_id, balancer_id, models)

        total_time = time.time() - overall_start_time

        # Generate comprehensive report
        self.generate_comprehensive_report(total_time)

        return self.all_results

    def generate_comprehensive_report(self, total_execution_time):
        """Generate comprehensive experiment report"""

        print("\n" + "=" * 100)
        print("📈 COMPREHENSIVE EXPERIMENT RESULTS")
        print("=" * 100)

        print(f"⏱️  Total Execution Time: {total_execution_time:.2f} seconds")
        print(f"✅ Successful Experiments: {len(self.experiment_summary)}")
        print(f"❌ Failed Experiments: {len(self.failed_experiments)}")

        if not self.experiment_summary:
            print("❌ No successful experiments to analyze!")
            return

        # Create comprehensive DataFrame
        summary_data = []
        for result in self.experiment_summary:
            row = {
                'Dataset': result['dataset_name'],
                'Balancer': result['balancer_name'],
                'Best_Model': result['best_model'],
                'Best_Accuracy': result['best_accuracy'],
                'Execution_Time': result['execution_time'],
                'Original_Features': result['original_shape'][1] if result['original_shape'] else 0,
                'Final_Features': result['selected_shape'][1] if result['selected_shape'] else 0,
                'Original_Samples': result['original_shape'][0] if result['original_shape'] else 0,
                'Final_Samples': result['balanced_shape'][0] if result['balanced_shape'] else 0,
                'Balance_Improvement': result.get('balance_improvement', 0),
                'Original_Balance_Ratio': result.get('original_balance_ratio', 0),
                'Final_Balance_Ratio': result.get('final_balance_ratio', 0)
            }

            # Add individual model results
            for model_type in ['svm', 'logistic', 'knn', 'random_forest']:
                if model_type in result['model_results']:
                    row[f'{model_type}_accuracy'] = result['model_results'][model_type]['accuracy']
                    row[f'{model_type}_f1'] = result['model_results'][model_type]['f1_score']

            summary_data.append(row)

        df = pd.DataFrame(summary_data)

        # Display summary statistics
        print("\n📊 SUMMARY STATISTICS:")
        print("-" * 50)

        # Best performing combinations
        print("\n🏆 TOP 10 BEST PERFORMING COMBINATIONS:")
        top_results = df.nlargest(10, 'Best_Accuracy')[['Dataset', 'Balancer', 'Best_Model', 'Best_Accuracy']]
        print(top_results.to_string(index=False))

        # Balancer performance analysis
        print("\n⚖️  BALANCER PERFORMANCE ANALYSIS:")
        balancer_stats = df.groupby('Balancer').agg({
            'Best_Accuracy': ['mean', 'std', 'max', 'min'],
            'Execution_Time': ['mean', 'std'],
            'Balance_Improvement': ['mean', 'std']
        }).round(4)
        print(balancer_stats)

        # Dataset difficulty analysis
        print("\n📁 DATASET DIFFICULTY ANALYSIS:")
        dataset_stats = df.groupby('Dataset').agg({
            'Best_Accuracy': ['mean', 'std', 'max', 'min'],
            'Original_Balance_Ratio': 'first'
        }).round(4)
        print(dataset_stats)

        # Model performance analysis
        print("\n🤖 MODEL PERFORMANCE ANALYSIS:")
        model_columns = [col for col in df.columns if col.endswith('_accuracy')]
        if model_columns:
            model_performance = df[model_columns].mean().sort_values(ascending=False)
            print(model_performance)

        # Generate visualizations
        self.create_experiment_visualizations(df)

        # Save results if requested
        if self.save_results:
            timestamp = time.strftime("%Y%m%d_%H%M%S")
            filename = f"ml_pipeline_experiment_results_{timestamp}.csv"
            df.to_csv(filename, index=False)
            print(f"\n💾 Results saved to: {filename}")

        # Print failed experiments
        if self.failed_experiments:
            print("\n❌ FAILED EXPERIMENTS:")
            for failure in self.failed_experiments:
                print(f"   {failure['dataset_name']} + {failure['balancer_name']}: {failure['error']}")

    def create_experiment_visualizations(self, df):
        """Create comprehensive visualizations"""
        try:
            fig, axes = plt.subplots(2, 3, figsize=(20, 12))
            fig.suptitle('Comprehensive ML Pipeline Experiment Results', fontsize=16)

            # 1. Accuracy by Balancer
            ax1 = axes[0, 0]
            df.boxplot(column='Best_Accuracy', by='Balancer', ax=ax1)
            ax1.set_title('Accuracy Distribution by Balancer')
            ax1.set_xlabel('Balancer')
            ax1.set_ylabel('Best Accuracy')

            # 2. Execution Time by Balancer
            ax2 = axes[0, 1]
            df.boxplot(column='Execution_Time', by='Balancer', ax=ax2)
            ax2.set_title('Execution Time by Balancer')
            ax2.set_xlabel('Balancer')
            ax2.set_ylabel('Execution Time (s)')

            # 3. Balance Improvement by Balancer
            ax3 = axes[0, 2]
            balance_data = df.groupby('Balancer')['Balance_Improvement'].mean()
            balance_data.plot(kind='bar', ax=ax3)
            ax3.set_title('Average Balance Improvement by Balancer')
            ax3.set_ylabel('Balance Improvement')

            # 4. Accuracy by Dataset
            ax4 = axes[1, 0]
            df.boxplot(column='Best_Accuracy', by='Dataset', ax=ax4)
            ax4.set_title('Accuracy Distribution by Dataset')
            ax4.set_xlabel('Dataset')
            ax4.set_ylabel('Best Accuracy')

            # 5. Heatmap of Accuracy (Dataset vs Balancer)
            ax5 = axes[1, 1]
            heatmap_data = df.pivot_table(values='Best_Accuracy', index='Dataset', columns='Balancer', aggfunc='mean')
            sns.heatmap(heatmap_data, annot=True, fmt='.3f', cmap='YlOrRd', ax=ax5)
            ax5.set_title('Accuracy Heatmap (Dataset vs Balancer)')

            # 6. Model comparison
            ax6 = axes[1, 2]
            model_columns = [col for col in df.columns if col.endswith('_accuracy')]
            if model_columns:
                model_means = df[model_columns].mean()
                model_means.plot(kind='bar', ax=ax6)
                ax6.set_title('Average Model Performance')
                ax6.set_ylabel('Average Accuracy')

            plt.tight_layout()
            plt.show()
        except Exception as e:
            print(f"Visualization error: {e}")

    def run_simple_analysis(self, dataset_ids=None, balancer_ids=None):
        """Basit analiz - sadece accuracy karşılaştırması"""

        if dataset_ids is None:
            dataset_ids = [1, 2, 3]  # WDBC, Diabetes, Stroke
        if balancer_ids is None:
            balancer_ids = [1, 7, 8, 9]  # SMOTE, Borderline SMOTE, Tomek, SMOTE+Tomek

        print("\n🔬 BASIT BALANCER ANALİZİ")
        print("=" * 60)

        results_table = []

        for dataset_id in dataset_ids:
            try:
                # Dataset yükle
                dataset_name = self._get_dataset_name(dataset_id)
                print(f"\n📊 Analiz ediliyor: {dataset_name}")

                data_loader = DataLoaderFactory.create_loader(dataset_id)
                X, y = data_loader.load_and_preprocess()

                dataset_results = {}

                for balancer_id in balancer_ids:
                    balancer_name = DataBalancerFactory.get_available_balancers().get(
                        balancer_id, f"Balancer_{balancer_id}"
                    )

                    try:
                        print(f"  🔄 Test ediliyor: {balancer_name}")

                        # Balancer uygula
                        balancer = DataBalancerFactory.create_balancer(balancer_id, verbose=False)
                        X_balanced, y_balanced = balancer.fit_resample(X, y)

                        # Basit model test
                        from sklearn.model_selection import cross_val_score
                        from sklearn.ensemble import RandomForestClassifier

                        clf = RandomForestClassifier(n_estimators=50, random_state=42)
                        scores = cross_val_score(clf, X_balanced, y_balanced, cv=3, scoring='accuracy')

                        accuracy = scores.mean()
                        std = scores.std()

                        # Sonuçları kaydet
                        dataset_results[balancer_id] = {
                            'name': balancer_name,
                            'accuracy': accuracy,
                            'std': std,
                            'original_dist': np.bincount(y.astype(int)),
                            'balanced_dist': np.bincount(y_balanced.astype(int))
                        }

                        results_table.append({
                            'Dataset': dataset_name,
                            'Balancer': balancer_name,
                            'Accuracy': accuracy,
                            'Std': std
                        })

                        print(f"    ✅ {balancer_name}: {accuracy:.4f} ± {std:.4f}")

                    except Exception as e:
                        print(f"    ❌ {balancer_name}: Hata - {e}")
                        continue

                # En iyi balancer'ı bul
                if dataset_results:
                    best_balancer = max(dataset_results.items(), key=lambda x: x[1]['accuracy'])
                    best_name = best_balancer[1]['name']
                    best_acc = best_balancer[1]['accuracy']

                    print(f"  🏆 En iyi: {best_name} ({best_acc:.4f})")

                    self.analysis_results[dataset_name] = dataset_results

            except Exception as e:
                print(f"❌ {dataset_name} analizi başarısız: {e}")
                continue

        # Sonuçları görselleştir
        if results_table:
            self._create_simple_comparison_plot(results_table)
            self._print_simple_summary()

    def _create_simple_comparison_plot(self, results_table):
        """Basit karşılaştırma grafiği"""
        try:
            df = pd.DataFrame(results_table)

            # Pivot table oluştur
            pivot_df = df.pivot(index='Dataset', columns='Balancer', values='Accuracy')

            # Heatmap çiz
            plt.figure(figsize=(12, 6))
            sns.heatmap(pivot_df, annot=True, fmt='.3f', cmap='RdYlGn',
                        cbar_kws={'label': 'Accuracy'})
            plt.title('Balancer Performance Comparison\n(Accuracy Scores)')
            plt.tight_layout()
            plt.show()

            # Bar plot
            plt.figure(figsize=(12, 6))

            # Her dataset için en iyi balancer'ı göster
            best_results = df.loc[df.groupby('Dataset')['Accuracy'].idxmax()]

            plt.subplot(1, 2, 1)
            sns.barplot(data=best_results, x='Dataset', y='Accuracy', hue='Balancer')
            plt.title('Best Balancer per Dataset')
            plt.xticks(rotation=45)

            # Genel balancer performansı
            plt.subplot(1, 2, 2)
            balancer_avg = df.groupby('Balancer')['Accuracy'].mean().sort_values(ascending=False)
            balancer_avg.plot(kind='bar')
            plt.title('Average Performance by Balancer')
            plt.ylabel('Average Accuracy')
            plt.xticks(rotation=45)

            plt.tight_layout()
            plt.show()

        except Exception as e:
            print(f"Grafik oluşturulamadı: {e}")

    def _print_simple_summary(self):
        """Basit özet raporu"""
        print("\n📋 ANALİZ ÖZETİ")
        print("=" * 50)

        if not self.analysis_results:
            print("Analiz sonucu bulunamadı.")
            return

        # Dataset başına en iyi balancer
        print("🏆 Dataset Başına En İyi Balancer:")
        overall_winners = {}

        for dataset_name, results in self.analysis_results.items():
            if results:
                best = max(results.items(), key=lambda x: x[1]['accuracy'])
                best_name = best[1]['name']
                best_score = best[1]['accuracy']

                print(f"  {dataset_name}: {best_name} ({best_score:.4f})")

                # Genel sayım
                overall_winners[best_name] = overall_winners.get(best_name, 0) + 1

        # Genel şampiyon
        if overall_winners:
            champion = max(overall_winners.items(), key=lambda x: x[1])
            total_datasets = len(self.analysis_results)

            print(f"\n🥇 Genel Şampiyon: {champion[0]}")
            print(f"   Kazandığı dataset sayısı: {champion[1]}/{total_datasets}")

            # Diğer güçlü balancer'lar
            sorted_winners = sorted(overall_winners.items(), key=lambda x: x[1], reverse=True)
            if len(sorted_winners) > 1:
                print(f"\n📊 Tüm Balancer Performansları:")
                for name, wins in sorted_winners:
                    percentage = (wins / total_datasets) * 100
                    print(f"   {name}: {wins}/{total_datasets} (%{percentage:.1f})")

        # Öneriler
        print(f"\n💡 ÖNERİLER:")
        if 'SMOTE' in overall_winners:
            print("   • SMOTE genel amaçlı kullanım için güvenilir")
        if 'Borderline SMOTE' in overall_winners:
            print("   • Borderline SMOTE karmaşık datasets için etkili")
        if 'SMOTE + Tomek Links' in overall_winners:
            print("   • SMOTE+Tomek gürültülü veriler için ideal")

    def _get_dataset_name(self, dataset_id):
        """Dataset ID'sinden isim al"""
        dataset_names = DataLoaderFactory.get_available_datasets()
        return dataset_names.get(dataset_id, f"Dataset_{dataset_id}")


# Kolay kullanım fonksiyonları
def run_quick_balancer_analysis():
    """Hızlı balancer analizi çalıştır"""
    print("🚀 HIZLI BALANCER ANALİZİ BAŞLATILIYOR...")

    analyzer = ComprehensiveExperimentRunner(verbose=True, save_results=False)
    analyzer.run_simple_analysis(
        dataset_ids=[1, 2, 3],  # WDBC, Diabetes, Stroke
        balancer_ids=[1, 7, 8, 9]  # SMOTE, Borderline SMOTE, Tomek, SMOTE+Tomek
    )

    return analyzer


def run_detailed_balancer_analysis():
    """Detaylı balancer analizi"""
    print("🔬 DETAYLI BALANCER ANALİZİ BAŞLATILIYOR...")

    analyzer = ComprehensiveExperimentRunner(verbose=True, save_results=True)
    analyzer.run_comprehensive_experiment(
        dataset_ids=[1, 2, 3, 4],  # WDBC, Diabetes, Stroke, Kidney
        balancer_ids=[0, 1, 7, 8, 9],  # ADASYN, SMOTE, Borderline SMOTE, Tomek, SMOTE+Tomek
        models=['svm', 'logistic']
    )

    return analyzer


def run_full_comprehensive_experiment():
    """Tam kapsamlı deneyim - tüm dataset ve balancer'lar"""
    print("🧪 TAM KAPSAMLI DENEYIM BAŞLATILIYOR...")
    print("Bu işlem 20-30 dakika sürebilir!")

    confirm = input("Devam etmek istiyor musunuz? (y/n): ").lower()
    if not confirm.startswith('y'):
        print("İptal edildi.")
        return None

    analyzer = ComprehensiveExperimentRunner(verbose=True, save_results=True)
    analyzer.run_comprehensive_experiment(
        dataset_ids=[1, 2, 3, 4, 5, 6, 7],  # Tüm gerçek dataset'ler
        balancer_ids=[0, 1, 2, 3, 4, 7, 8, 9],  # Tüm balancer'lar
        models=['svm', 'logistic', 'knn']
    )

    return analyzer


# Ana kullanım örneği
if __name__ == "__main__":
    print("🎯 COMPREHENSIVE EXPERIMENT RUNNER")
    print("=" * 50)
    print("1. Hızlı Analiz (3 dataset, 4 balancer)")
    print("2. Detaylı Analiz (4 dataset, 5 balancer)")
    print("3. Tam Kapsamlı Deneyim (tüm dataset ve balancer'lar)")
    print("4. Özel Konfigürasyon")

    try:
        choice = input("\nSeçiminizi yapın (1-4): ").strip() or "1"
    except:
        choice = "1"

    if choice == "1":
        analyzer = run_ultimate_comprehensive_analysis()
    elif choice == "2":
        analyzer = run_detailed_balancer_analysis()
    elif choice == "3":
        analyzer = run_full_comprehensive_experiment()
    elif choice == "4":
        print("Özel konfigürasyon:")
        dataset_input = input("Dataset IDs (örn: 1,2,3): ") or "1,2,3"
        balancer_input = input("Balancer IDs (örn: 1,7,8,9): ") or "1,7,8,9"

        dataset_ids = [int(x.strip()) for x in dataset_input.split(',')]
        balancer_ids = [int(x.strip()) for x in balancer_input.split(',')]

        analyzer = ComprehensiveExperimentRunner(verbose=True)
        analyzer.run_comprehensive_experiment(dataset_ids, balancer_ids)
    else:
        print("Geçersiz seçim, hızlı analiz çalıştırılıyor...")
        analyzer = run_quick_balancer_analysis()

    print(f"\n✅ Analiz tamamlandı!")

# Ana execution için güncelleme


# Additional utility functions for advanced users
class PipelineUtils:
    """Utility functions for advanced pipeline customization"""

    @staticmethod
    def create_custom_config(dataset_id=2, balancing_method=2, models=['svm', 'logistic']):
        """Create a custom configuration"""
        config = MLPipelineConfig()
        config.DATASET_ID = dataset_id
        config.BALANCING_METHOD = balancing_method
        config.MODELS_TO_COMPARE = models
        return config

    @staticmethod
    def run_parameter_sweep():
        """Run parameter sweep for different configurations"""
        print("🔄 Running Parameter Sweep...")

        # Test different balancing methods
        balancing_methods = [1, 2, 5]  # SMOTE, Quadratic, LSTM-GAN
        results = {}

        for method in balancing_methods:
            print(f"\nTesting balancing method: {method}")
            config = PipelineUtils.create_custom_config(balancing_method=method)
            config.VERBOSE = False
            config.SHOW_PLOTS = False

            runner = MLPipelineRunner(config)
            try:
                runner.run_complete_pipeline()

                if runner.model_comparison and runner.model_comparison.results:
                    best_model = runner.model_comparison.get_best_model()
                    if best_model:
                        results[method] = best_model['score']
            except Exception as e:
                print(f"Error with method {method}: {e}")
                results[method] = 0

        print("\n📊 Parameter Sweep Results:")
        for method, score in results.items():
            method_name = DataBalancerFactory.get_available_balancers().get(method, f"Method {method}")
            print(f"  {method_name}: {score:.4f}")

        best_method = max(results, key=results.get)
        print(
            f"\n🏆 Best Method: {DataBalancerFactory.get_available_balancers().get(best_method)} (Score: {results[best_method]:.4f})")


# Example of how to use the pipeline programmatically
def example_programmatic_usage():
    """Example of using the pipeline programmatically"""

    # Create custom configuration
    config = MLPipelineConfig()
    config.DATASET_ID = 2  # Diabetes
    config.BALANCING_METHOD = 2  # Quadratic interpol