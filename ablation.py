import numpy as np
import random
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import accuracy_score
from sklearn.base import BaseEstimator, TransformerMixin
from imblearn.over_sampling import BorderlineSMOTE
from imblearn.under_sampling import TomekLinks
from imblearn.combine import SMOTETomek
from enhanced_synthetic_metrics import (
    comprehensive_synthetic_evaluation,
    evaluate_tstr_trtr_trts,
    print_tstr_report,
    calculate_dcr_distance,
    calculate_uniqueness,
    print_diversity_privacy_report
)
from comprehensive_balancer_analysis import ComprehensiveSyntheticDataAnalyzer
def convert_numpy_to_native(obj):
    """
    Recursively convert numpy arrays and numpy types to Python native types for JSON serialization.
    """
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    elif isinstance(obj, np.integer):
        return int(obj)
    elif isinstance(obj, np.floating):
        return float(obj)
    elif isinstance(obj, np.bool_):
        return bool(obj)
    elif isinstance(obj, dict):
        return {key: convert_numpy_to_native(value) for key, value in obj.items()}
    elif isinstance(obj, (list, tuple)):
        return [convert_numpy_to_native(item) for item in obj]
    else:
        return obj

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
            'G:/kodlar/databalance/datasets/testsn.csv',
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
            'G:/kodlar/databalance/datasets/framingham.csv',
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

    def __init__(self, file_path='G:/kodlar/databalance/datasets/diabetes.csv'):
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

    def __init__(self, file_path='G:/kodlar/databalance/datasets/wdbc.csv'):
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

    def __init__(self, file_path='G:/kodlar/databalance/datasets/stroke.csv'):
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

    def __init__(self, file_path='G:/kodlar/databalance/datasets/kidney.csv'):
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

    def __init__(self, file_path='G:/kodlar/databalance/datasets/wpbc.csv'):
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
        """Apply GAN-based balancing"""
        start_time = time.time()

        if self.verbose:
            print(f"Applying {self.__class__.__name__} balancing...")

        try:
            minority_data, majority_data, _, _ = self._separate_classes(X, y)

            # ✅ Feature analysis için orijinal minority’yi sakla
            self.last_original_minority_ = minority_data.copy()
            self.last_feature_names_ = list(X.columns) if hasattr(X, "columns") else None

            minority_count = minority_data.shape[0]
            majority_count = majority_data.shape[0]
            synthetic_count = majority_count - minority_count

            if synthetic_count <= 0:
                if self.verbose:
                    print("Data is already balanced")
                self.last_synthetic_minority_ = np.empty((0, minority_data.shape[1]))
                return X, y

            # Limit synthetic count for stability
            synthetic_count = min(synthetic_count, minority_count * 2)

            # Senin mevcut mantığın:
            noise_dim = min(synthetic_count, 50)
            feature_dim = X.shape[1]

            minority_data_prepared = self._prepare_minority_data(minority_data, noise_dim)

            # Train GAN
            self._train_gan(minority_data_prepared, noise_dim, feature_dim)

            # Generate synthetic data
            synthetic_data = self._generate_synthetic_data(synthetic_count, noise_dim, feature_dim)

            # ✅ Feature analysis için sentetik minority’yi sakla
            self.last_synthetic_minority_ = synthetic_data.copy()

            # Combine original minority data with synthetic data
            balanced_minority = np.concatenate([minority_data, synthetic_data], axis=0)

            # Combine with majority data
            X_resampled, y_resampled = self._combine_balanced_data(
                balanced_minority, majority_data, minority_class, majority_class  # ✅ DOĞRU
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

            # ✅ başarısız olursa da None bırakma
            self.last_synthetic_minority_ = np.empty((0, X.shape[1]))
            return X, y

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


import numpy as np
import tensorflow as tf
from tensorflow.keras.optimizers import Adam

# ============================================================================
# OPT.PY İÇİN GAN SINIFLARININ TAM DEĞİŞTİRİLMESİ
# Satır 1352-1600 arasını bu kodla değiştirin
# ============================================================================

from sklearn.preprocessing import MinMaxScaler
from tensorflow.keras import Sequential
from tensorflow.keras.layers import Dense, LeakyReLU, BatchNormalization, Dropout
from tensorflow.keras.optimizers import Adam
# ============================================================================
# FINAL GAN SINIFLARININ TAM KODU - LSTM/GRU İLE
# opt.py'deki satır 1352-1600 arasını bu kodla DEĞİŞTİRİN
# ============================================================================

from sklearn.preprocessing import MinMaxScaler
from tensorflow.keras.layers import TimeDistributed

import numpy as np
import time
import tensorflow as tf
from tensorflow.keras.models import Sequential, Model
from tensorflow.keras.layers import Dense, LeakyReLU, BatchNormalization, Dropout, Input, Concatenate, Lambda, Layer
from tensorflow.keras.optimizers import Adam
from sklearn.preprocessing import MinMaxScaler


class MinibatchDiscrimination(Layer):
    """Minibatch discrimination layer"""

    def __init__(self, num_kernels=50, kernel_dim=5, **kwargs):
        super().__init__(**kwargs)
        self.num_kernels = num_kernels
        self.kernel_dim = kernel_dim

    def build(self, input_shape):
        self.kernel = self.add_weight(
            name='kernel',
            shape=(input_shape[-1], self.num_kernels * self.kernel_dim),
            initializer='glorot_uniform',
            trainable=True
        )
        super().build(input_shape)

    def call(self, x):
        batch_size = tf.shape(x)[0]

        activation = tf.matmul(x, self.kernel)
        activation = tf.reshape(activation, (batch_size, self.num_kernels, self.kernel_dim))

        diffs = tf.expand_dims(activation, 0) - tf.expand_dims(activation, 1)
        abs_diffs = tf.reduce_sum(tf.abs(diffs), axis=3)
        minibatch_features = tf.reduce_sum(tf.exp(-abs_diffs), axis=1)

        return tf.concat([x, minibatch_features], axis=1)

    def compute_output_shape(self, input_shape):
        return (input_shape[0], input_shape[1] + self.num_kernels)


class BaseGANBalancer(BaseDataBalancer):
    """Base GAN with Mode Collapse Prevention - WORKING VERSION"""

    def __init__(self, categorical_indices=None,
                 epochs=150, batch_size=32, learning_rate=0.0002,
                 interpolation_method='linear', random_state=42, verbose=False,
                 correlation_penalty_weight=0.5,
                 statistical_penalty_weight=0.3,
                 categorical_penalty_weight=1.5,
                 range_preservation_weight=0.4,
                 diversity_weight=0.3,
                 label_smoothing=0.1,
                 use_minibatch_disc=True,
                 feature_matching_weight=0.2):

        super().__init__(random_state, verbose)

        self.epochs = max(epochs, 200) if epochs == 10 else epochs
        self.batch_size = max(batch_size, 32) if batch_size == 1 else batch_size
        self.learning_rate = learning_rate
        self.interpolation_method = interpolation_method
        self.noise_dim = 4

        self.correlation_penalty_weight = correlation_penalty_weight
        self.statistical_penalty_weight = statistical_penalty_weight
        self.categorical_penalty_weight = categorical_penalty_weight
        self.range_preservation_weight = range_preservation_weight
        self.diversity_weight = diversity_weight
        self.feature_matching_weight = feature_matching_weight

        self.label_smoothing = label_smoothing
        self.use_minibatch_disc = use_minibatch_disc

        self.categorical_indices = categorical_indices or []
        self.continuous_indices = []

        self.generator = None
        self.discriminator = None
        self.gan = None
        self.scaler = MinMaxScaler(feature_range=(-1, 1))
        self.feature_extractor = None

        if not TF_AVAILABLE:
            raise ImportError("TensorFlow is required for GAN")

        tf.get_logger().setLevel('ERROR')

    def _build_generator(self, input_dim):
        """Generator"""

        if len(self.categorical_indices) == 0:
            model = Sequential([
                Dense(256, input_dim=self.noise_dim),
                LeakyReLU(0.2),
                BatchNormalization(momentum=0.8),
                Dropout(0.3),

                Dense(512),
                LeakyReLU(0.2),
                BatchNormalization(momentum=0.8),
                Dropout(0.3),

                Dense(256),
                LeakyReLU(0.2),
                BatchNormalization(momentum=0.8),
                Dropout(0.2),

                Dense(128),
                LeakyReLU(0.2),
                BatchNormalization(momentum=0.8),

                Dense(input_dim, activation='tanh')
            ], name='base_generator')

            return model

        else:
            noise_input = Input(shape=(self.noise_dim,))

            x = Dense(256)(noise_input)
            x = LeakyReLU(0.2)(x)
            x = BatchNormalization()(x)
            x = Dropout(0.3)(x)

            x = Dense(512)(x)
            x = LeakyReLU(0.2)(x)
            x = BatchNormalization()(x)
            x = Dropout(0.3)(x)

            x = Dense(256)(x)
            x = LeakyReLU(0.2)(x)
            x = BatchNormalization()(x)

            outputs = []

            for i in range(input_dim):
                if i in self.categorical_indices:
                    feat = Dense(32, activation='relu')(x)
                    logits = Dense(2, name=f'cat_logits_{i}')(feat)
                    feat = Lambda(lambda z: tf.nn.softmax(z / 0.3)[:, 1:2],
                                  name=f'cat_feat_{i}')(logits)
                else:
                    feat = Dense(32, activation='relu')(x)
                    feat = Dense(1, activation='tanh', name=f'cont_feat_{i}')(feat)

                outputs.append(feat)

            combined = Concatenate()(outputs) if len(outputs) > 1 else outputs[0]

            return Model(noise_input, combined, name='mixed_generator')

    def _build_discriminator(self, input_dim):
        """Discriminator with minibatch discrimination"""

        inputs = Input(shape=(input_dim,))

        x = Dense(256)(inputs)
        x = LeakyReLU(0.2)(x)
        x = Dropout(0.3)(x)

        x = Dense(128)(x)
        x = LeakyReLU(0.2)(x)
        x = Dropout(0.3)(x)

        if self.use_minibatch_disc:
            x = MinibatchDiscrimination(num_kernels=50, kernel_dim=5)(x)

        x = Dense(64)(x)
        x = LeakyReLU(0.2)(x)
        x = Dropout(0.2)(x)

        output = Dense(1, activation='sigmoid')(x)

        model = Model(inputs, output, name='discriminator')
        self.feature_extractor = Model(inputs, x, name='feature_extractor')

        return model

    def _calculate_correlation_penalty(self, real_batch, fake_batch):
        try:
            real_corr = np.corrcoef(real_batch, rowvar=False)
            fake_corr = np.corrcoef(fake_batch, rowvar=False)

            if np.isnan(real_corr).any() or np.isnan(fake_corr).any():
                return 0.0

            corr_diff = np.linalg.norm(real_corr - fake_corr, 'fro')
            n_features = real_batch.shape[1]
            max_possible_diff = np.sqrt(2 * n_features * n_features)
            penalty = corr_diff / max_possible_diff

            return float(penalty)

        except Exception as e:
            if self.verbose:
                print(f"⚠️ Correlation penalty error: {e}")
            return 0.0

    def _calculate_statistical_penalty(self, real_batch, fake_batch):
        try:
            if len(self.continuous_indices) == 0:
                return 0.0

            penalties = []

            for i in self.continuous_indices:
                real_col = real_batch[:, i]
                fake_col = fake_batch[:, i]

                mean_diff = abs(np.mean(real_col) - np.mean(fake_col))

                real_std = np.std(real_col)
                fake_std = np.std(fake_col)
                std_diff = abs(real_std - fake_std) / (real_std + 1e-8)

                real_range = np.ptp(real_col)
                fake_range = np.ptp(fake_col)
                range_diff = abs(real_range - fake_range) / (real_range + 1e-8)

                feature_penalty = mean_diff + std_diff + range_diff
                penalties.append(feature_penalty)

            return float(np.mean(penalties))

        except Exception as e:
            if self.verbose:
                print(f"⚠️ Statistical penalty error: {e}")
            return 0.0

    def _calculate_categorical_penalty(self, real_batch, fake_batch):
        if len(self.categorical_indices) == 0:
            return 0.0

        try:
            penalties = []

            for idx in self.categorical_indices:
                fake_col = fake_batch[:, idx]
                deviation_from_binary = np.abs(fake_col - 0.5)
                penalty = 1.0 - (2.0 * deviation_from_binary.mean())
                penalties.append(penalty)

            return float(np.mean(penalties))

        except Exception as e:
            if self.verbose:
                print(f"⚠️ Categorical penalty error: {e}")
            return 0.0

    def _calculate_range_preservation_penalty(self, real_batch, fake_batch):
        try:
            if len(self.continuous_indices) == 0:
                return 0.0

            penalties = []

            for i in self.continuous_indices:
                real_col = real_batch[:, i]
                fake_col = fake_batch[:, i]

                real_min, real_max = real_col.min(), real_col.max()
                fake_min, fake_max = fake_col.min(), fake_col.max()

                real_range = real_max - real_min
                fake_range = fake_max - fake_min

                if real_range < 1e-8:
                    continue

                range_ratio = abs(fake_range - real_range) / real_range
                min_shift = abs(fake_min - real_min) / real_range
                max_shift = abs(fake_max - real_max) / real_range

                penalty = range_ratio + min_shift + max_shift
                penalties.append(penalty)

            return float(np.mean(penalties)) if penalties else 0.0

        except Exception as e:
            if self.verbose:
                print(f"⚠️ Range penalty error: {e}")
            return 0.0

    def _calculate_diversity_penalty(self, fake_batch):
        try:
            n_samples = len(fake_batch)

            if n_samples < 2:
                return 0.0

            distances = []
            n_pairs = min(50, n_samples * (n_samples - 1) // 2)

            for _ in range(n_pairs):
                i, j = np.random.choice(n_samples, 2, replace=False)
                dist = np.linalg.norm(fake_batch[i] - fake_batch[j])
                distances.append(dist)

            avg_distance = np.mean(distances)
            max_possible_dist = np.sqrt(fake_batch.shape[1]) * 2
            normalized_dist = avg_distance / max_possible_dist
            penalty = 1.0 - normalized_dist

            return float(penalty)

        except Exception as e:
            if self.verbose:
                print(f"⚠️ Diversity penalty error: {e}")
            return 0.0

    def _calculate_feature_matching_loss(self, real_batch, fake_batch):
        try:
            real_features = self.feature_extractor.predict(real_batch, verbose=0)
            fake_features = self.feature_extractor.predict(fake_batch, verbose=0)

            feature_diff = np.mean(np.square(real_features.mean(axis=0) - fake_features.mean(axis=0)))

            return float(feature_diff)

        except Exception as e:
            if self.verbose:
                print(f"⚠️ Feature matching error: {e}")
            return 0.0

    def _post_process_categorical(self, synthetic_data):
        if len(self.categorical_indices) == 0:
            return synthetic_data

        synthetic_processed = synthetic_data.copy()

        for idx in self.categorical_indices:
            col = synthetic_data[:, idx]
            threshold = np.median(col)
            threshold = np.clip(threshold, 0.4, 0.6)
            synthetic_processed[:, idx] = (col >= threshold).astype(float)

        return synthetic_processed

    def _select_diverse_samples(self, candidates, n_needed):
        """Greedy diversity selection"""
        if len(candidates) <= n_needed:
            return np.arange(len(candidates))

        selected = []
        remaining = list(range(len(candidates)))

        first_idx = np.random.choice(remaining)
        selected.append(first_idx)
        remaining.remove(first_idx)

        # Speed optimization: sample only 100 candidates max
        max_check = min(100, len(remaining))

        while len(selected) < n_needed and remaining:
            max_min_dist = -1
            best_idx = None

            check_indices = np.random.choice(remaining, size=min(max_check, len(remaining)), replace=False)

            for idx in check_indices:
                min_dist = float('inf')
                for sel_idx in selected[-10:]:  # Only check last 10 selected
                    dist = np.linalg.norm(candidates[idx] - candidates[sel_idx])
                    min_dist = min(min_dist, dist)

                if min_dist > max_min_dist:
                    max_min_dist = min_dist
                    best_idx = idx

            if best_idx is not None:
                selected.append(best_idx)
                remaining.remove(best_idx)
            else:
                break

        if len(selected) < n_needed:
            extra_needed = n_needed - len(selected)
            extra = np.random.choice(remaining, size=min(extra_needed, len(remaining)), replace=False)
            selected.extend(extra.tolist())

        return np.array(selected)

    def fit_resample(self, X, y):
        """GAN with mode collapse prevention"""
        start_time = time.time()

        all_indices = set(range(X.shape[1]))
        cat_indices = set(self.categorical_indices)
        self.continuous_indices = sorted(list(all_indices - cat_indices))

        if self.verbose:
            print(f"\nApplying {self.__class__.__name__} with Mode Collapse Prevention...")
            print(f"  Continuous: {len(self.continuous_indices)}, Categorical: {len(self.categorical_indices)}")
            print(f"  Minibatch Disc: {self.use_minibatch_disc}, Label Smoothing: {self.label_smoothing}")

        try:
            unique, counts = np.unique(y, return_counts=True)
            minority_class = unique[np.argmin(counts)]
            majority_class = unique[np.argmax(counts)]

            X_minority = X[y == minority_class]
            X_majority = X[y == majority_class]

            if self.verbose:
                print(f"  Minority class: {len(X_minority)}, Majority class: {len(X_majority)}")

            if len(X_minority) >= len(X_majority):
                if self.verbose:
                    print("  Already balanced")
                self.execution_time_ = time.time() - start_time
                return X, y

            X_minority_scaled = X_minority.copy()
            if len(self.continuous_indices) > 0:
                X_minority_scaled[:, self.continuous_indices] = \
                    self.scaler.fit_transform(X_minority[:, self.continuous_indices])

            input_dim = X.shape[1]

            if self.verbose:
                print(f"  Building models...")

            self.generator = self._build_generator(input_dim)
            self.discriminator = self._build_discriminator(input_dim)

            self.discriminator.compile(
                optimizer=Adam(learning_rate=self.learning_rate, beta_1=0.5),
                loss='binary_crossentropy',
                metrics=['accuracy']
            )

            self.discriminator.trainable = False
            self.gan = Sequential([self.generator, self.discriminator])
            self.gan.compile(
                optimizer=Adam(learning_rate=self.learning_rate * 0.5, beta_1=0.5),
                loss='binary_crossentropy'
            )
            self.discriminator.trainable = True

            if self.verbose:
                print(f"  Training for {self.epochs} epochs...")

            best_g_loss = float('inf')
            patience = 0
            actual_batch_size = min(self.batch_size, len(X_minority_scaled))

            correlation_history = []
            diversity_history = []

            for epoch in range(self.epochs):
                idx = np.random.randint(0, len(X_minority_scaled), actual_batch_size)
                real_batch = X_minority_scaled[idx]

                valid = np.ones((actual_batch_size, 1)) * (1.0 - self.label_smoothing)
                fake = np.zeros((actual_batch_size, 1)) + self.label_smoothing

                noise = np.random.normal(0, 1, (actual_batch_size, self.noise_dim))
                fake_batch = self.generator.predict(noise, verbose=0)

                d_loss_real = self.discriminator.train_on_batch(real_batch, valid)
                d_loss_fake = self.discriminator.train_on_batch(fake_batch, fake)

                for _ in range(2):
                    noise = np.random.normal(0, 1, (actual_batch_size, self.noise_dim))
                    g_loss_adv = self.gan.train_on_batch(noise, valid)

                    fake_batch_for_penalty = self.generator.predict(noise, verbose=0)

                    corr_penalty = self._calculate_correlation_penalty(real_batch, fake_batch_for_penalty)
                    stat_penalty = self._calculate_statistical_penalty(real_batch, fake_batch_for_penalty)
                    cat_penalty = self._calculate_categorical_penalty(real_batch, fake_batch_for_penalty)
                    range_penalty = self._calculate_range_preservation_penalty(real_batch, fake_batch_for_penalty)
                    diversity_penalty = self._calculate_diversity_penalty(fake_batch_for_penalty)
                    feature_matching_loss = self._calculate_feature_matching_loss(real_batch, fake_batch_for_penalty)

                    g_loss = (g_loss_adv +
                              (self.correlation_penalty_weight * corr_penalty) +
                              (self.statistical_penalty_weight * stat_penalty) +
                              (self.categorical_penalty_weight * cat_penalty) +
                              (self.range_preservation_weight * range_penalty) +
                              (self.diversity_weight * diversity_penalty) +
                              (self.feature_matching_weight * feature_matching_loss))

                correlation_history.append(corr_penalty)
                diversity_history.append(diversity_penalty)

                if self.verbose and (epoch + 1) % 50 == 0:
                    d_loss = 0.5 * (d_loss_real[0] + d_loss_fake[0]) if isinstance(d_loss_real, list) else 0.5 * (
                                d_loss_real + d_loss_fake)
                    print(f"  Epoch {epoch + 1}/{self.epochs} - D: {d_loss:.4f}, G: {g_loss:.4f}, "
                          f"Corr: {np.mean(correlation_history[-50:]):.4f}, "
                          f"Div: {np.mean(diversity_history[-50:]):.4f}")

                if g_loss < best_g_loss:
                    best_g_loss = g_loss
                    patience = 0
                else:
                    patience += 1

                if patience >= 50 and epoch > 100:
                    if self.verbose:
                        print(f"  Early stop at epoch {epoch + 1}")
                    break

            n_needed = len(X_majority) - len(X_minority)
            n_generate = int(n_needed * 1.5)

            if self.verbose:
                print(f"  Generating {n_generate} synthetic samples...")

            noise = np.random.normal(0, 1, (n_generate, self.noise_dim))
            synthetic_scaled = self.generator.predict(noise, verbose=0)

            if self.verbose:
                print(f"  Generated shape: {synthetic_scaled.shape}")

            synthetic_scaled = self._post_process_categorical(synthetic_scaled)

            if len(self.continuous_indices) > 0:
                for idx in self.continuous_indices:
                    synthetic_scaled[:, idx] = np.clip(synthetic_scaled[:, idx], -0.95, 0.95)

            synthetic_data = synthetic_scaled.copy()
            if len(self.continuous_indices) > 0:
                synthetic_data[:, self.continuous_indices] = \
                    self.scaler.inverse_transform(synthetic_scaled[:, self.continuous_indices])

            if self.verbose:
                print(f"  Applying quality filter...")

            self.discriminator.trainable = False
            quality = self.discriminator.predict(synthetic_scaled, verbose=0).flatten()
            self.discriminator.trainable = True

            quality_threshold = np.percentile(quality, 40)
            diverse_candidates_mask = quality > quality_threshold
            diverse_candidates = synthetic_data[diverse_candidates_mask]

            if self.verbose:
                print(f"  Quality filter: {len(diverse_candidates)}/{len(synthetic_data)} passed")

            if len(diverse_candidates) >= n_needed:
                selected_indices = self._select_diverse_samples(diverse_candidates, n_needed)
                synthetic_data = diverse_candidates[selected_indices]
            else:
                best_idx = np.argsort(quality)[-n_needed:]
                synthetic_data = synthetic_data[best_idx]

            if self.verbose:
                print(f"  Final synthetic samples: {len(synthetic_data)}")

            X_balanced = np.vstack([X_minority, X_majority, synthetic_data])
            y_balanced = np.hstack([
                np.full(len(X_minority), minority_class),
                np.full(len(X_majority), majority_class),
                np.full(len(synthetic_data), minority_class)
            ])

            idx = np.random.permutation(len(X_balanced))
            X_balanced = X_balanced[idx]
            y_balanced = y_balanced[idx]

            self.execution_time_ = time.time() - start_time

            if self.verbose:
                print(f"  Done in {self.execution_time_:.2f}s")
                print(f"  Final dataset: {len(X_balanced)} samples")

            return X_balanced, y_balanced

        except Exception as e:
            if self.verbose:
                print(f"  ❌ GAN error: {e}")
                import traceback
                traceback.print_exc()
            self.execution_time_ = time.time() - start_time
            return X, y


from tensorflow.keras.layers import LSTM, Reshape, TimeDistributed


class LSTMGANBalancer(BaseGANBalancer):
    """LSTM-GAN with mode collapse prevention"""

    def __init__(self, categorical_indices=None,
                 epochs=200, batch_size=32, learning_rate=0.0002,
                 correlation_penalty_weight=2.5,
                 statistical_penalty_weight=1.5,
                 categorical_penalty_weight=2.0,
                 range_preservation_weight=1.2,
                 diversity_weight=0.2,
                 label_smoothing=0.1,
                 use_minibatch_disc=True,
                 feature_matching_weight=0.15,
                 random_state=42, verbose=False,
                 **kwargs):

        super().__init__(
            categorical_indices=categorical_indices,
            epochs=epochs,
            batch_size=batch_size,
            learning_rate=learning_rate,
            correlation_penalty_weight=correlation_penalty_weight,
            statistical_penalty_weight=statistical_penalty_weight,
            categorical_penalty_weight=categorical_penalty_weight,
            range_preservation_weight=range_preservation_weight,
            diversity_weight=diversity_weight,
            label_smoothing=label_smoothing,
            use_minibatch_disc=use_minibatch_disc,
            feature_matching_weight=feature_matching_weight,
            random_state=random_state,
            verbose=verbose,
            **kwargs
        )

    def _build_generator(self, input_dim):
        if len(self.categorical_indices) == 0:
            model = Sequential([
                Dense(input_dim * 16, input_dim=self.noise_dim),
                LeakyReLU(0.2),
                BatchNormalization(),
                Reshape((input_dim, 16)),

                LSTM(16, return_sequences=True),
                BatchNormalization(),
                Dropout(0.3),

                LSTM(8, return_sequences=True),
                BatchNormalization(),
                Dropout(0.3),

                TimeDistributed(Dense(8, activation='relu')),
                TimeDistributed(Dense(1, activation='tanh')),
                Reshape((input_dim,))
            ], name='lstm_generator')

            return model

        else:
            noise_input = Input(shape=(self.noise_dim,))

            x = Dense(input_dim * 16)(noise_input)
            x = LeakyReLU(0.2)(x)
            x = BatchNormalization()(x)
            x = Reshape((input_dim, 16))(x)

            x = LSTM(16, return_sequences=True)(x)
            x = BatchNormalization()(x)
            x = Dropout(0.3)(x)

            x = LSTM(8, return_sequences=True)(x)
            x = BatchNormalization()(x)
            x = Dropout(0.3)(x)

            outputs = []
            for i in range(input_dim):
                feat = Lambda(lambda z: z[:, i, :])(x)
                feat = Dense(8, activation='relu')(feat)

                if i in self.categorical_indices:
                    logits = Dense(2, name=f'cat_logits_{i}')(feat)
                    feat = Lambda(lambda z: tf.nn.softmax(z / 0.3)[:, 1:2],
                                  name=f'cat_{i}')(logits)
                else:
                    feat = Dense(1, activation='tanh', name=f'cont_{i}')(feat)

                outputs.append(feat)

            combined = Concatenate()(outputs) if len(outputs) > 1 else outputs[0]

            return Model(noise_input, combined, name='lstm_mixed_generator')

    def _build_discriminator(self, input_dim):
        inputs = Input(shape=(input_dim,))

        x = Dense(input_dim * 32)(inputs)
        x = LeakyReLU(0.2)(x)
        x = Reshape((input_dim, 32))(x)

        x = LSTM(32, return_sequences=True)(x)
        x = Dropout(0.3)(x)

        x = LSTM(16, return_sequences=False)(x)
        x = Dropout(0.3)(x)

        if self.use_minibatch_disc:
            x = MinibatchDiscrimination(num_kernels=50, kernel_dim=5)(x)

        x = Dense(8, activation='relu')(x)
        output = Dense(1, activation='sigmoid')(x)

        model = Model(inputs, output, name='lstm_discriminator')
        self.feature_extractor = Model(inputs, x, name='lstm_feature_extractor')

        return model


from tensorflow.keras.layers import GRU


class GRUGANBalancer(BaseGANBalancer):
    """GRU-GAN with mode collapse prevention"""

    def __init__(self, categorical_indices=None,
                 epochs=200, batch_size=32, noise_dim=32,
                 embedding_size=64, rnn_units=[128, 64],
                 dropout_rate=0.3, dense_units=32,
                 learning_rate=0.0002,
                 correlation_penalty_weight=0.8,
                 statistical_penalty_weight=0.6,
                 categorical_penalty_weight=1.5,
                 range_preservation_weight=0.5,
                 diversity_weight=0.4,
                 label_smoothing=0.1,
                 use_minibatch_disc=True,
                 feature_matching_weight=0.2,
                 random_state=42, verbose=False,
                 **kwargs):

        super().__init__(
            categorical_indices=categorical_indices,
            epochs=epochs,
            batch_size=batch_size,
            learning_rate=learning_rate,
            correlation_penalty_weight=correlation_penalty_weight,
            statistical_penalty_weight=statistical_penalty_weight,
            categorical_penalty_weight=categorical_penalty_weight,
            range_preservation_weight=range_preservation_weight,
            diversity_weight=diversity_weight,
            label_smoothing=label_smoothing,
            use_minibatch_disc=use_minibatch_disc,
            feature_matching_weight=feature_matching_weight,
            random_state=random_state,
            verbose=verbose,
            **kwargs
        )

        self.noise_dim = noise_dim
        self.embedding_size = embedding_size
        self.rnn_units = rnn_units
        self.dropout_rate = dropout_rate
        self.dense_units = dense_units

    def _build_generator(self, input_dim):
        if len(self.categorical_indices) == 0:
            model = Sequential([
                Dense(input_dim * self.embedding_size, input_dim=self.noise_dim),
                LeakyReLU(0.2),
                BatchNormalization(),
                Reshape((input_dim, self.embedding_size)),
            ])

            for units in self.rnn_units:
                model.add(GRU(units, return_sequences=True))
                model.add(BatchNormalization())
                model.add(Dropout(self.dropout_rate))

            model.add(TimeDistributed(Dense(self.dense_units, activation='relu')))
            model.add(TimeDistributed(Dense(1, activation='tanh')))
            model.add(Reshape((input_dim,)))

            return model

        else:
            noise_input = Input(shape=(self.noise_dim,))

            x = Dense(input_dim * self.embedding_size)(noise_input)
            x = LeakyReLU(0.2)(x)
            x = BatchNormalization()(x)
            x = Reshape((input_dim, self.embedding_size))(x)

            for units in self.rnn_units:
                x = GRU(units, return_sequences=True)(x)
                x = BatchNormalization()(x)
                x = Dropout(self.dropout_rate)(x)

            outputs = []
            for i in range(input_dim):
                feat = Lambda(lambda z: z[:, i, :])(x)
                feat = Dense(self.dense_units, activation='relu')(feat)

                if i in self.categorical_indices:
                    logits = Dense(2, name=f'cat_logits_{i}')(feat)
                    feat = Lambda(lambda z: tf.nn.softmax(z / 0.3)[:, 1:2],
                                  name=f'cat_{i}')(logits)
                else:
                    feat = Dense(1, activation='tanh', name=f'cont_{i}')(feat)

                outputs.append(feat)

            combined = Concatenate()(outputs) if len(outputs) > 1 else outputs[0]

            return Model(noise_input, combined, name='gru_mixed_generator')

    def _build_discriminator(self, input_dim):
        disc_embedding = self.embedding_size // 2
        disc_units = [u // 2 for u in self.rnn_units]

        inputs = Input(shape=(input_dim,))

        x = Dense(input_dim * disc_embedding)(inputs)
        x = LeakyReLU(0.2)(x)
        x = Reshape((input_dim, disc_embedding))(x)

        for i, units in enumerate(disc_units):
            return_seq = (i < len(disc_units) - 1)
            x = GRU(units, return_sequences=return_seq)(x)
            x = Dropout(self.dropout_rate)(x)

        if self.use_minibatch_disc:
            x = MinibatchDiscrimination(num_kernels=50, kernel_dim=5)(x)

        x = Dense(16, activation='relu')(x)
        output = Dense(1, activation='sigmoid')(x)

        model = Model(inputs, output, name='gru_discriminator')
        self.feature_extractor = Model(inputs, x, name='gru_feature_extractor')

        return model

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


import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import mean_absolute_error
from scipy.stats import spearmanr
import os
from pathlib import Path


class PerDatasetCorrelationAnalyzer:
    """Her veri seti için detaylı correlation analizi yapar"""

    def __init__(self, output_dir="correlation_analysis_per_dataset"):
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(exist_ok=True)
        self.results = {}

    def analyze_dataset_correlation(self, X_original, X_synthetic,
                                    dataset_name="Dataset",
                                    feature_names=None):
        """
        Tek bir veri seti için kapsamlı correlation analizi

        Parameters:
        -----------
        X_original : array-like
            Orijinal veri
        X_synthetic : array-like
            Sentetik veri
        dataset_name : str
            Veri setinin adı
        feature_names : list, optional
            Özellik isimleri

        Returns:
        --------
        dict : Analiz sonuçları
        """

        print(f"\n{'=' * 80}")
        print(f"📊 CORRELATION ANALYSIS: {dataset_name}")
        print(f"{'=' * 80}")

        # DataFrame'e çevir
        if feature_names is None:
            feature_names = [f"Feature_{i}" for i in range(X_original.shape[1])]

        df_original = pd.DataFrame(X_original, columns=feature_names)
        df_synthetic = pd.DataFrame(X_synthetic, columns=feature_names)

        # Correlation matrisleri hesapla
        corr_original = df_original.corr()
        corr_synthetic = df_synthetic.corr()

        # Metrikleri hesapla
        results = self._calculate_correlation_metrics(
            corr_original, corr_synthetic, feature_names
        )

        results['dataset_name'] = dataset_name
        results['n_features'] = len(feature_names)
        results['n_original'] = len(X_original)
        results['n_synthetic'] = len(X_synthetic)

        # Sonuçları kaydet
        self.results[dataset_name] = results

        # Görselleştirme
        self._create_comprehensive_visualization(
            corr_original, corr_synthetic, results,
            dataset_name, feature_names
        )

        # Özet yazdır
        self._print_summary(results)

        return results

    def _calculate_correlation_metrics(self, corr_orig, corr_synth, feature_names):
        """Correlation metrikleri hesapla"""

        # Üst üçgen alınır (diagonal hariç)
        mask = np.triu(np.ones_like(corr_orig, dtype=bool), k=1)

        # Flatten correlations
        orig_values = corr_orig.values[mask]
        synth_values = corr_synth.values[mask]

        # 1. Mean Absolute Error
        mae = mean_absolute_error(orig_values, synth_values)

        # 2. Max Absolute Error
        max_ae = np.max(np.abs(orig_values - synth_values))

        # 3. Preservation Score (1 - normalized MAE)
        preservation_score = 1 - (mae / 2)  # Normalize to [0, 1]

        # 4. Spearman Correlation (rank correlation)
        spearman_corr, spearman_p = spearmanr(orig_values, synth_values)

        # 5. Frobenius Norm Difference
        frobenius_diff = np.linalg.norm(corr_orig.values - corr_synth.values, 'fro')

        # 6. Pairwise comparison
        pairwise_comparisons = []
        feature_count = len(feature_names)

        for i in range(feature_count):
            for j in range(i + 1, feature_count):
                orig_corr = corr_orig.iloc[i, j]
                synth_corr = corr_synth.iloc[i, j]
                abs_diff = abs(orig_corr - synth_corr)

                pairwise_comparisons.append({
                    'feature_1': feature_names[i],
                    'feature_2': feature_names[j],
                    'original_correlation': orig_corr,
                    'synthetic_correlation': synth_corr,
                    'absolute_difference': abs_diff,
                    'relative_difference': abs_diff / (abs(orig_corr) + 1e-10)
                })

        # 7. Preservation rate (korelasyonların ne kadarı iyi korunmuş)
        threshold = 0.1
        well_preserved = sum(1 for p in pairwise_comparisons if p['absolute_difference'] < threshold)
        preservation_rate = well_preserved / len(pairwise_comparisons)

        # 8. Correlation strength preservation
        orig_strong = sum(1 for v in orig_values if abs(v) > 0.5)
        synth_strong = sum(1 for v in synth_values if abs(v) > 0.5)

        orig_moderate = sum(1 for v in orig_values if 0.3 < abs(v) <= 0.5)
        synth_moderate = sum(1 for v in synth_values if 0.3 < abs(v) <= 0.5)

        orig_weak = sum(1 for v in orig_values if abs(v) <= 0.3)
        synth_weak = sum(1 for v in synth_values if abs(v) <= 0.3)

        return {
            'mean_absolute_error': mae,
            'max_absolute_error': max_ae,
            'preservation_score': preservation_score,
            'spearman_correlation': spearman_corr,
            'spearman_p_value': spearman_p,
            'frobenius_norm_difference': frobenius_diff,
            'preservation_rate': preservation_rate,
            'pairwise_comparisons': pairwise_comparisons,
            'correlation_matrices': {
                'original': corr_orig,
                'synthetic': corr_synth
            },
            'strength_distribution': {
                'original': {'strong': orig_strong, 'moderate': orig_moderate, 'weak': orig_weak},
                'synthetic': {'strong': synth_strong, 'moderate': synth_moderate, 'weak': synth_weak}
            }
        }

    def _create_comprehensive_visualization(self, corr_orig, corr_synth,
                                            results, dataset_name, feature_names):
        """Kapsamlı görselleştirme oluştur"""

        # 3x3 grid
        fig = plt.figure(figsize=(20, 18))
        gs = fig.add_gridspec(3, 3, hspace=0.3, wspace=0.3)

        # 1. Original Correlation Heatmap
        ax1 = fig.add_subplot(gs[0, 0])
        sns.heatmap(corr_orig, annot=True, fmt='.2f', cmap='RdBu_r',
                    center=0, vmin=-1, vmax=1, square=True, ax=ax1,
                    cbar_kws={'label': 'Correlation'})
        ax1.set_title('Original Data - Correlation Matrix', fontweight='bold', fontsize=12)
        ax1.set_xticklabels(ax1.get_xticklabels(), rotation=45, ha='right')

        # 2. Synthetic Correlation Heatmap
        ax2 = fig.add_subplot(gs[0, 1])
        sns.heatmap(corr_synth, annot=True, fmt='.2f', cmap='RdBu_r',
                    center=0, vmin=-1, vmax=1, square=True, ax=ax2,
                    cbar_kws={'label': 'Correlation'})
        ax2.set_title('Synthetic Data - Correlation Matrix', fontweight='bold', fontsize=12)
        ax2.set_xticklabels(ax2.get_xticklabels(), rotation=45, ha='right')

        # 3. Difference Heatmap
        ax3 = fig.add_subplot(gs[0, 2])
        diff_matrix = corr_orig - corr_synth
        sns.heatmap(diff_matrix, annot=True, fmt='.2f', cmap='coolwarm',
                    center=0, square=True, ax=ax3,
                    cbar_kws={'label': 'Difference'})
        ax3.set_title('Difference (Original - Synthetic)', fontweight='bold', fontsize=12)
        ax3.set_xticklabels(ax3.get_xticklabels(), rotation=45, ha='right')

        # 4. Scatter Plot: Original vs Synthetic Correlations
        ax4 = fig.add_subplot(gs[1, 0])
        mask = np.triu(np.ones_like(corr_orig, dtype=bool), k=1)
        orig_values = corr_orig.values[mask]
        synth_values = corr_synth.values[mask]

        ax4.scatter(orig_values, synth_values, alpha=0.6, s=100, edgecolors='black')
        ax4.plot([-1, 1], [-1, 1], 'r--', linewidth=2, label='Perfect Match')
        ax4.set_xlabel('Original Correlation', fontsize=11)
        ax4.set_ylabel('Synthetic Correlation', fontsize=11)
        ax4.set_title('Correlation Preservation Scatter', fontweight='bold', fontsize=12)
        ax4.legend()
        ax4.grid(True, alpha=0.3)
        ax4.set_xlim(-1, 1)
        ax4.set_ylim(-1, 1)

        # Add R² value
        r_squared = np.corrcoef(orig_values, synth_values)[0, 1] ** 2
        ax4.text(0.05, 0.95, f'R² = {r_squared:.3f}',
                 transform=ax4.transAxes, fontsize=11,
                 verticalalignment='top',
                 bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.8))

        # 5. Error Distribution
        ax5 = fig.add_subplot(gs[1, 1])
        errors = np.abs(orig_values - synth_values)
        ax5.hist(errors, bins=30, alpha=0.7, color='steelblue', edgecolor='black')
        ax5.axvline(results['mean_absolute_error'], color='red',
                    linestyle='--', linewidth=2, label=f"MAE = {results['mean_absolute_error']:.3f}")
        ax5.set_xlabel('Absolute Error', fontsize=11)
        ax5.set_ylabel('Frequency', fontsize=11)
        ax5.set_title('Error Distribution', fontweight='bold', fontsize=12)
        ax5.legend()
        ax5.grid(True, alpha=0.3)

        # 6. Top 10 Worst Preserved Pairs
        ax6 = fig.add_subplot(gs[1, 2])
        pairwise = sorted(results['pairwise_comparisons'],
                          key=lambda x: x['absolute_difference'], reverse=True)[:10]

        pair_labels = [f"{p['feature_1'][:6]}-{p['feature_2'][:6]}" for p in pairwise]
        errors_worst = [p['absolute_difference'] for p in pairwise]

        colors = ['red' if e > 0.2 else 'orange' if e > 0.1 else 'yellow' for e in errors_worst]
        bars = ax6.barh(range(len(pair_labels)), errors_worst, color=colors, alpha=0.7)
        ax6.set_yticks(range(len(pair_labels)))
        ax6.set_yticklabels(pair_labels, fontsize=9)
        ax6.set_xlabel('Absolute Error', fontsize=11)
        ax6.set_title('Top 10 Worst Preserved Pairs', fontweight='bold', fontsize=12)
        ax6.grid(True, alpha=0.3, axis='x')

        # 7. Metrics Summary Box
        ax7 = fig.add_subplot(gs[2, 0])
        ax7.axis('off')

        summary_text = f"""
CORRELATION METRICS SUMMARY

Mean Absolute Error (MAE):
  {results['mean_absolute_error']:.4f}

Max Absolute Error:
  {results['max_absolute_error']:.4f}

Preservation Score:
  {results['preservation_score']:.4f}
  {'✅ Excellent' if results['preservation_score'] > 0.9 else '⭐ Good' if results['preservation_score'] > 0.8 else '⚠️ Fair' if results['preservation_score'] > 0.7 else '❌ Poor'}

Spearman Correlation:
  {results['spearman_correlation']:.4f}
  (p-value: {results['spearman_p_value']:.4e})

Preservation Rate:
  {results['preservation_rate'] * 100:.1f}% pairs preserved well
  (difference < 0.1)

Frobenius Norm Diff:
  {results['frobenius_norm_difference']:.4f}
        """

        ax7.text(0.1, 0.95, summary_text, transform=ax7.transAxes,
                 fontsize=10, verticalalignment='top', fontfamily='monospace',
                 bbox=dict(boxstyle='round', facecolor='lightblue', alpha=0.8))

        # 8. Correlation Strength Distribution
        ax8 = fig.add_subplot(gs[2, 1])

        categories = ['Strong\n(|r|>0.5)', 'Moderate\n(0.3<|r|≤0.5)', 'Weak\n(|r|≤0.3)']
        orig_counts = [
            results['strength_distribution']['original']['strong'],
            results['strength_distribution']['original']['moderate'],
            results['strength_distribution']['original']['weak']
        ]
        synth_counts = [
            results['strength_distribution']['synthetic']['strong'],
            results['strength_distribution']['synthetic']['moderate'],
            results['strength_distribution']['synthetic']['weak']
        ]

        x = np.arange(len(categories))
        width = 0.35

        bars1 = ax8.bar(x - width / 2, orig_counts, width, label='Original',
                        alpha=0.8, color='steelblue')
        bars2 = ax8.bar(x + width / 2, synth_counts, width, label='Synthetic',
                        alpha=0.8, color='coral')

        ax8.set_xlabel('Correlation Strength Category', fontsize=11)
        ax8.set_ylabel('Number of Pairs', fontsize=11)
        ax8.set_title('Correlation Strength Distribution', fontweight='bold', fontsize=12)
        ax8.set_xticks(x)
        ax8.set_xticklabels(categories)
        ax8.legend()
        ax8.grid(True, alpha=0.3, axis='y')

        # Add value labels on bars
        for bars in [bars1, bars2]:
            for bar in bars:
                height = bar.get_height()
                ax8.text(bar.get_x() + bar.get_width() / 2., height,
                         f'{int(height)}',
                         ha='center', va='bottom', fontsize=9)

        # 9. Feature-wise Error Analysis
        ax9 = fig.add_subplot(gs[2, 2])

        # Her feature için ortalama hata hesapla
        feature_errors = {}
        for i, feature in enumerate(feature_names):
            errors_for_feature = []
            for j in range(len(feature_names)):
                if i != j:
                    orig_corr = corr_orig.iloc[i, j]
                    synth_corr = corr_synth.iloc[i, j]
                    errors_for_feature.append(abs(orig_corr - synth_corr))
            feature_errors[feature] = np.mean(errors_for_feature)

        sorted_features = sorted(feature_errors.items(), key=lambda x: x[1], reverse=True)
        top_n = min(10, len(sorted_features))
        features_plot = [f[0][:10] for f in sorted_features[:top_n]]
        errors_plot = [f[1] for f in sorted_features[:top_n]]

        colors_feat = ['red' if e > 0.15 else 'orange' if e > 0.1 else 'green'
                       for e in errors_plot]

        ax9.barh(range(len(features_plot)), errors_plot, color=colors_feat, alpha=0.7)
        ax9.set_yticks(range(len(features_plot)))
        ax9.set_yticklabels(features_plot, fontsize=9)
        ax9.set_xlabel('Mean Correlation Error', fontsize=11)
        ax9.set_title('Feature-wise Correlation Error', fontweight='bold', fontsize=12)
        ax9.grid(True, alpha=0.3, axis='x')

        # Ana başlık
        plt.suptitle(f'CORRELATION ANALYSIS: {dataset_name}',
                     fontsize=16, fontweight='bold', y=0.995)

        # Kaydet
        output_path = self.output_dir / f"{dataset_name.replace(' ', '_')}_correlation_analysis.png"
        plt.savefig(output_path, dpi=300, bbox_inches='tight')
        plt.close()

        print(f"✅ Visualization saved: {output_path}")

    def _print_summary(self, results):
        """Özet bilgileri yazdır"""

        print(f"\n📊 CORRELATION ANALYSIS SUMMARY")
        print(f"{'─' * 80}")
        print(f"Dataset: {results['dataset_name']}")
        print(f"Features: {results['n_features']}")
        print(f"Original Samples: {results['n_original']}")
        print(f"Synthetic Samples: {results['n_synthetic']}")
        print(f"\n{'─' * 80}")
        print(f"KEY METRICS:")
        print(f"{'─' * 80}")
        print(f"  Mean Absolute Error:    {results['mean_absolute_error']:.4f}")
        print(f"  Max Absolute Error:     {results['max_absolute_error']:.4f}")
        print(f"  Preservation Score:     {results['preservation_score']:.4f}")
        print(f"  Spearman Correlation:   {results['spearman_correlation']:.4f}")
        print(f"  Preservation Rate:      {results['preservation_rate'] * 100:.1f}%")
        print(f"  Frobenius Norm Diff:    {results['frobenius_norm_difference']:.4f}")

        # Quality assessment
        score = results['preservation_score']
        if score > 0.9:
            quality = "✅ EXCELLENT"
        elif score > 0.8:
            quality = "⭐ GOOD"
        elif score > 0.7:
            quality = "⚠️  FAIR"
        else:
            quality = "❌ POOR"

        print(f"\n  Overall Quality:        {quality}")
        print(f"{'─' * 80}\n")

    def analyze_multiple_datasets(self, dataset_dict, feature_names_dict=None):
        """
        Birden fazla veri seti için analiz yap

        Parameters:
        -----------
        dataset_dict : dict
            {dataset_name: (X_original, X_synthetic)} format
        feature_names_dict : dict, optional
            {dataset_name: feature_names} format
        """

        print(f"\n{'=' * 80}")
        print(f"🔬 ANALYZING MULTIPLE DATASETS")
        print(f"{'=' * 80}")
        print(f"Total Datasets: {len(dataset_dict)}")

        for dataset_name, (X_orig, X_synth) in dataset_dict.items():
            feature_names = None
            if feature_names_dict and dataset_name in feature_names_dict:
                feature_names = feature_names_dict[dataset_name]

            self.analyze_dataset_correlation(
                X_orig, X_synth, dataset_name, feature_names
            )

        # Comparative summary
        self._create_comparative_summary()

    def _create_comparative_summary(self):
        """Tüm veri setleri için karşılaştırmalı özet"""

        if len(self.results) < 2:
            return

        print(f"\n{'=' * 80}")
        print(f"📈 COMPARATIVE SUMMARY - ALL DATASETS")
        print(f"{'=' * 80}\n")

        # Karşılaştırma tablosu
        comparison_data = []
        for dataset_name, results in self.results.items():
            comparison_data.append({
                'Dataset': dataset_name,
                'MAE': results['mean_absolute_error'],
                'Preservation Score': results['preservation_score'],
                'Spearman': results['spearman_correlation'],
                'Preservation Rate': results['preservation_rate']
            })

        df_comparison = pd.DataFrame(comparison_data)
        print(df_comparison.to_string(index=False))

        # En iyi ve en kötü
        best_idx = df_comparison['Preservation Score'].idxmax()
        worst_idx = df_comparison['Preservation Score'].idxmin()

        print(f"\n{'─' * 80}")
        print(f"🏆 Best Dataset:  {df_comparison.iloc[best_idx]['Dataset']}")
        print(f"   Preservation Score: {df_comparison.iloc[best_idx]['Preservation Score']:.4f}")
        print(f"\n❌ Worst Dataset: {df_comparison.iloc[worst_idx]['Dataset']}")
        print(f"   Preservation Score: {df_comparison.iloc[worst_idx]['Preservation Score']:.4f}")
        print(f"{'─' * 80}\n")

        # Karşılaştırmalı görselleştirme
        self._create_comparative_visualization(df_comparison)

        # CSV olarak kaydet
        csv_path = self.output_dir / "correlation_comparison_summary.csv"
        df_comparison.to_csv(csv_path, index=False)
        print(f"✅ Comparison summary saved: {csv_path}")

    def _create_comparative_visualization(self, df_comparison):
        """Karşılaştırmalı görselleştirme"""

        fig, axes = plt.subplots(2, 2, figsize=(16, 12))

        datasets = df_comparison['Dataset'].values
        x_pos = np.arange(len(datasets))

        # 1. MAE Comparison
        ax1 = axes[0, 0]
        colors = ['green' if mae < 0.1 else 'orange' if mae < 0.2 else 'red'
                  for mae in df_comparison['MAE']]
        bars = ax1.bar(x_pos, df_comparison['MAE'], color=colors, alpha=0.7)
        ax1.set_xticks(x_pos)
        ax1.set_xticklabels(datasets, rotation=45, ha='right')
        ax1.set_ylabel('Mean Absolute Error')
        ax1.set_title('MAE Comparison Across Datasets', fontweight='bold')
        ax1.grid(True, alpha=0.3, axis='y')

        # Add values on bars
        for bar in bars:
            height = bar.get_height()
            ax1.text(bar.get_x() + bar.get_width() / 2., height,
                     f'{height:.3f}',
                     ha='center', va='bottom', fontsize=9)

        # 2. Preservation Score Comparison
        ax2 = axes[0, 1]
        colors = ['green' if ps > 0.9 else 'lightgreen' if ps > 0.8 else 'orange' if ps > 0.7 else 'red'
                  for ps in df_comparison['Preservation Score']]
        bars = ax2.bar(x_pos, df_comparison['Preservation Score'], color=colors, alpha=0.7)
        ax2.set_xticks(x_pos)
        ax2.set_xticklabels(datasets, rotation=45, ha='right')
        ax2.set_ylabel('Preservation Score')
        ax2.set_title('Preservation Score Comparison', fontweight='bold')
        ax2.axhline(y=0.9, color='green', linestyle='--', alpha=0.5, label='Excellent (>0.9)')
        ax2.axhline(y=0.8, color='orange', linestyle='--', alpha=0.5, label='Good (>0.8)')
        ax2.legend()
        ax2.grid(True, alpha=0.3, axis='y')
        ax2.set_ylim(0, 1)

        # Add values
        for bar in bars:
            height = bar.get_height()
            ax2.text(bar.get_x() + bar.get_width() / 2., height,
                     f'{height:.3f}',
                     ha='center', va='bottom', fontsize=9)

        # 3. Spearman Correlation
        ax3 = axes[1, 0]
        ax3.bar(x_pos, df_comparison['Spearman'], color='steelblue', alpha=0.7)
        ax3.set_xticks(x_pos)
        ax3.set_xticklabels(datasets, rotation=45, ha='right')
        ax3.set_ylabel('Spearman Correlation')
        ax3.set_title('Spearman Correlation Comparison', fontweight='bold')
        ax3.grid(True, alpha=0.3, axis='y')
        ax3.set_ylim(0, 1)

        # 4. Preservation Rate
        ax4 = axes[1, 1]
        ax4.bar(x_pos, df_comparison['Preservation Rate'] * 100, color='coral', alpha=0.7)
        ax4.set_xticks(x_pos)
        ax4.set_xticklabels(datasets, rotation=45, ha='right')
        ax4.set_ylabel('Preservation Rate (%)')
        ax4.set_title('Preservation Rate Comparison (pairs with error < 0.1)', fontweight='bold')
        ax4.grid(True, alpha=0.3, axis='y')
        ax4.set_ylim(0, 100)

        plt.suptitle('CORRELATION METRICS - DATASET COMPARISON',
                     fontsize=16, fontweight='bold')
        plt.tight_layout()

        output_path = self.output_dir / "correlation_comparison_charts.png"
        plt.savefig(output_path, dpi=300, bbox_inches='tight')
        plt.close()

        print(f"✅ Comparative visualization saved: {output_path}")



import matplotlib.patches as mpatches
from matplotlib.gridspec import GridSpec
from scipy import stats
from scipy.stats import mannwhitneyu, wilcoxon, friedmanchisquare
from sklearn.metrics import classification_report, confusion_matrix, roc_auc_score
import warnings

warnings.filterwarnings('ignore')


# ================== BALANCING PERFORMANCE ANALYZER ==================
# Ana koduna bu sınıfları ekle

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

class SystemMonitor:
    """Enhanced cross-platform system resource monitor"""

    @staticmethod
    def get_memory_usage():
        """Get detailed memory usage information - ENHANCED"""
        try:
            # Virtual memory (RAM)
            virtual_mem = psutil.virtual_memory()

            # Current process memory
            process = psutil.Process()
            process_mem = process.memory_info()

            return {
                # System memory (GB)
                'total_ram_gb': virtual_mem.total / (1024 ** 3),
                'available_ram_gb': virtual_mem.available / (1024 ** 3),
                'used_ram_gb': virtual_mem.used / (1024 ** 3),
                'ram_percent': virtual_mem.percent,

                # Process memory (MB) - Ana kullanım
                'process_memory_mb': process_mem.rss / (1024 ** 2),
                'process_memory_vms_mb': process_mem.vms / (1024 ** 2),

                # ENHANCED: Additional memory metrics
                'free_ram_gb': virtual_mem.free / (1024 ** 3),
                'cached_ram_gb': getattr(virtual_mem, 'cached', 0) / (1024 ** 3),
                'buffers_ram_gb': getattr(virtual_mem, 'buffers', 0) / (1024 ** 3),
                'shared_ram_gb': getattr(virtual_mem, 'shared', 0) / (1024 ** 3),
            }
        except Exception:
            return {
                'total_ram_gb': 0.0, 'available_ram_gb': 0.0, 'used_ram_gb': 0.0,
                'ram_percent': 0.0, 'process_memory_mb': 0.0, 'process_memory_vms_mb': 0.0,
                'free_ram_gb': 0.0, 'cached_ram_gb': 0.0, 'buffers_ram_gb': 0.0, 'shared_ram_gb': 0.0
            }

    @staticmethod
    def get_cpu_usage():
        """Get enhanced CPU usage information"""
        try:
            # Overall CPU usage
            cpu_percent = psutil.cpu_percent(interval=0.1)

            # ENHANCED: Per-core CPU usage
            cpu_per_core = psutil.cpu_percent(percpu=True, interval=0.1)

            # CPU frequency
            cpu_freq = psutil.cpu_freq()

            return {
                'cpu_percent': cpu_percent,
                'cpu_count': psutil.cpu_count(logical=True),
                'cpu_count_physical': psutil.cpu_count(logical=False),
                'cpu_per_core': cpu_per_core,
                'cpu_freq_current': cpu_freq.current if cpu_freq else 0,
                'cpu_freq_min': cpu_freq.min if cpu_freq else 0,
                'cpu_freq_max': cpu_freq.max if cpu_freq else 0,
            }
        except Exception:
            return {
                'cpu_percent': 0.0, 'cpu_count': 1, 'cpu_count_physical': 1,
                'cpu_per_core': [0.0], 'cpu_freq_current': 0, 'cpu_freq_min': 0, 'cpu_freq_max': 0
            }

    @staticmethod
    def get_system_info():
        """Get comprehensive system information - ENHANCED"""
        try:
            memory_info = SystemMonitor.get_memory_usage()
            cpu_info = SystemMonitor.get_cpu_usage()

            # ENHANCED: Disk usage
            try:
                disk_usage = psutil.disk_usage('.')
                disk_info = {
                    'disk_total_gb': disk_usage.total / (1024 ** 3),
                    'disk_used_gb': disk_usage.used / (1024 ** 3),
                    'disk_free_gb': disk_usage.free / (1024 ** 3),
                    'disk_percent': (disk_usage.used / disk_usage.total) * 100,
                }
            except:
                disk_info = {'disk_total_gb': 0, 'disk_used_gb': 0, 'disk_free_gb': 0, 'disk_percent': 0}

            # ENHANCED: Network I/O
            try:
                net_io = psutil.net_io_counters()
                network_info = {
                    'bytes_sent_mb': net_io.bytes_sent / (1024 ** 2),
                    'bytes_recv_mb': net_io.bytes_recv / (1024 ** 2),
                    'packets_sent': net_io.packets_sent,
                    'packets_recv': net_io.packets_recv,
                }
            except:
                network_info = {'bytes_sent_mb': 0, 'bytes_recv_mb': 0, 'packets_sent': 0, 'packets_recv': 0}

            # Combine all info
            system_info = {
                # Memory info (Ana kullanım - backward compatibility)
                'memory_usage_mb': memory_info['process_memory_mb'],
                'available_memory_gb': memory_info['available_ram_gb'],
                'total_memory_gb': memory_info['total_ram_gb'],
                'memory_percent': memory_info['ram_percent'],

                # CPU info (Ana kullanım - backward compatibility)
                'cpu_usage_percent': cpu_info['cpu_percent'],

                # Timestamp
                'timestamp': time.time(),

                # ENHANCED: All detailed metrics
                **memory_info,
                **cpu_info,
                **disk_info,
                **network_info
            }

            return system_info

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
    """Configuration class for ML Pipeline - UPDATED WITH OPTUNA FIXES"""

    # Dataset selection
    DATASET_ID = 2  # 0: Custom, 1: WDBC, 2: Diabetes, 3: Stroke, 4: Kidney, 5: WPBC

    # Feature selection
    USE_FEATURE_SELECTION = True
    TLBO_POPULATION_SIZE = 2
    TLBO_ITERATIONS = 50
    MIN_FEATURES = 10

    # Data balancing
    BALANCING_METHOD = 2  # 0: ADASYN, 1: SMOTE, 2: Quadratic, 3: Cubic, 4: None, 5: LSTM-GAN, 6: GRU-GAN
    GAN_EPOCHS = 30

    # Model training
    MODELS_TO_COMPARE = ['svm', 'logistic', 'knn', 'random_forest']
    TEST_SIZE = 0.2
    VALIDATION_SIZE = 0.2

    # OPTUNA OPTIMIZATION SETTINGS - NEW
    USE_OPTUNA_OPTIMIZATION = True
    OPTUNA_TRIALS = 30  # Reduced from 30 for faster execution
    OPTUNA_TIMEOUT = 90  # Reduced from 120 for faster execution

    # Balancer-specific Optuna settings
    OPTUNA_BALANCER_SETTINGS = {
        0: {'trials': 10, 'timeout': 120},  # ADASYN - more trials
        1: {'trials': 10, 'timeout': 120},  # SMOTE - more trials
        2: {'trials': 20, 'timeout': 60},  # Quadratic - fewer trials
        3: {'trials': 20, 'timeout': 60},  # Cubic - fewer trials
        4: {'trials': 1, 'timeout': 10},  # No balancing - minimal
        5: {'trials': 30, 'timeout': 180},  # LSTM-GAN - longer timeout
        6: {'trials': 30, 'timeout': 180},  # GRU-GAN - longer timeout
        7: {'trials': 15, 'timeout': 100},  # Borderline SMOTE
        8: {'trials': 5, 'timeout': 30},  # Tomek Links - minimal
        9: {'trials': 15, 'timeout': 120},  # SMOTE + Tomek
    }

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

    def run_synthetic_quality_only_return_results(self, random_state=42, calculate_mi=False):
        """
        Same as run_synthetic_quality_only but returns results dict for batch runs.
        Must be leakage-free:
          - split real → train/test
          - generate synthetic ONLY from train
          - call comprehensive_synthetic_evaluation(..., X_test_real=..., y_test_real=...)
        """
        from sklearn.model_selection import train_test_split

        # 1) Load + preprocess (senin pipeline’ındaki adımları kullan)
        # Burada varsayım: self.X_selected / self.y_selected veya benzeri oluşuyor.
        # Eğer senin runner’da farklı isimler varsa, bunları senin değişkenlerine göre düzelt.
        self.step_1_load_data()  # varsa
        self.step_2_feature_selection()  # varsa (ya da pass)
        # Sonuç: X = self.X_selected, y = self.y_selected
        X = self.X_selected
        y = self.y_selected

        # 2) Split first (leakage-free)
        X_train_real, X_test_real, y_train_real, y_test_real = train_test_split(
            X, y,
            test_size=0.3,
            random_state=random_state,
            stratify=y
        )

        # 3) Generate synthetic ONLY from train
        balancer_clean = DataBalancerFactory.create_balancer(
            self.config.BALANCING_METHOD,
            random_state=random_state
        )

        X_train_balanced, y_train_balanced = balancer_clean.fit_resample(
            X_train_real, y_train_real
        )

        # 4) Extract synthetic-only (⚠️ if your balancer does not append, adapt here)
        n_real = len(X_train_real)
        X_syn = X_train_balanced[n_real:]
        y_syn = y_train_balanced[n_real:]

        # Check if synthetic samples were generated
        if len(X_syn) == 0:
            # No synthetic samples generated - return error result
            return {
                "error": "No synthetic samples generated",
                "balancer": self.config.BALANCING_METHOD,
                "n_train_real": n_real,
                "n_train_balanced": len(X_train_balanced),
                "message": "Balancer did not generate any synthetic samples. This may happen with undersampling methods or when data is already balanced."
            }

        # 5) Evaluate (holdout)
        results = comprehensive_synthetic_evaluation(
            X_real=X_train_real,
            y_real=y_train_real,
            X_synthetic=X_syn,
            y_synthetic=y_syn,
            feature_names=getattr(self, "feature_names", None),
            random_state=random_state,
            classifier=None,  # istersen self.config’dan seç
            calculate_mi=calculate_mi,
            X_test_real=X_test_real,
            y_test_real=y_test_real
        )

        return results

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

    def step_3_5_evaluate_synthetic_quality(self):
        """Enhanced synthetic quality evaluation - FIX DATA LEAKAGE"""
        print("\n🔬 STEP 3.5: ENHANCED SYNTHETIC QUALITY EVALUATION")
        print("-" * 80)

        if self.X_balanced is None or len(self.X_balanced) <= len(self.X_selected):
            print("⚠️  No synthetic data. Skipping evaluation.")
            return

        # ✅ LEAKAGE'DAN KAÇINMAK İÇİN: Train/test split ÖNCE yap
        from sklearn.model_selection import train_test_split

        X_train_real, X_test_real, y_train_real, y_test_real = train_test_split(
            self.X_selected, self.y_selected,
            test_size=0.3,
            random_state=42,
            stratify=self.y_selected
        )

        print(f"\n📊 Data Split (to prevent leakage):")
        print(f"   X_train_real: {len(X_train_real)} samples")
        print(f"   X_test_real: {len(X_test_real)} samples")

        # ✅ Sentetik veriyi SADECE train'den yeniden üret
        print(f"\n🔄 Re-generating synthetic data from train only...")

        try:
            # Aynı balancer'ı kullan ama SADECE train'e uygula

            # Yeni balancer instance oluştur (aynı tipte)
            balancer_clean = DataBalancerFactory.create_balancer(
                self.config.BALANCING_METHOD,
                random_state=42
            )

            # SADECE train'den sentetik üret
            X_train_balanced, y_train_balanced = balancer_clean.fit_resample(
                X_train_real, y_train_real
            )

            # Sentetik kısmı ayır
            n_train_original = len(X_train_real)
            X_synthetic_clean = X_train_balanced[n_train_original:]
            y_synthetic_clean = y_train_balanced[n_train_original:]

            print(f"   ✅ Clean synthetic samples: {len(X_synthetic_clean)}")
            print(f"   (Generated from train only, test set never seen)")

        except Exception as e:
            print(f"   ❌ Could not regenerate synthetic: {e}")
            print(f"   Falling back to original (with leakage warning)")

            # Fallback: orijinal sentetik kullan ama uyarı ver
            n_original = len(self.X_selected)
            X_synthetic_clean = self.X_balanced[n_original:]
            y_synthetic_clean = self.y_balanced[n_original:]

            print(f"\n   ⚠️  WARNING: Using synthetic generated from FULL dataset!")
            print(f"   Results will have DATA LEAKAGE - TSTR will be overly optimistic!")

        # Şimdi temiz evaluation
        print(f"\n🧪 Running enhanced evaluation (leakage-free)...")

        results = comprehensive_synthetic_evaluation(
            X_real=X_train_real,
            y_real=y_train_real,
            X_synthetic=X_synthetic_clean,
            y_synthetic=y_synthetic_clean,
            X_test_real=X_test_real,
            y_test_real=y_test_real,
            random_state=42,
            calculate_mi=False
        )

        self.enhanced_synthetic_results = results

        # Özet yazdır
        print(f"\n{'=' * 80}")
        print(f"📋 ENHANCED QUALITY SUMMARY (Leakage-Free)")
        print(f"{'=' * 80}")

        tstr = results['utility']
        privacy = results['privacy']
        diversity = results['diversity']
        spearman = results['spearman']

        print(f"✓ TSTR Quality:        {tstr['TSTR_quality']}")
        print(f"✓ TSTR Accuracy:       {tstr['TSTR_accuracy']:.4f} (baseline: {tstr['TRTR_accuracy']:.4f})")
        print(f"✓ TRTS Beneficial:     {tstr['TRTS_beneficial']} ({tstr['TRTS_vs_TRTR_improvement']:+.4f})")
        print(f"✓ Privacy Risk:        {privacy['privacy_risk_percentage']:.1f}% samples too close")
        print(f"✓ Uniqueness:          {diversity['uniqueness_ratio']:.2%}")
        print(f"✓ Spearman Score:      {spearman['preservation_score']:.3f}")

        # Quality score
        quality_score = 0
        if tstr['TSTR_quality'] == 'Good':
            quality_score += 3
        if tstr['TRTS_beneficial'] == 'Yes':
            quality_score += 3
        if privacy['privacy_risk_percentage'] < 10:
            quality_score += 2
        if diversity['uniqueness_ratio'] > 0.95:
            quality_score += 1
        if spearman['preservation_score'] > 0.8:
            quality_score += 1

        print(f"\n🎯 Overall Quality Score: {quality_score}/10")

        if quality_score >= 8:
            print("✅ EXCELLENT: Synthetic data is high quality!")
        elif quality_score >= 6:
            print("⭐ GOOD: Synthetic data is acceptable")
        elif quality_score >= 4:
            print("⚠️  FAIR: Synthetic data has some issues")
        else:
            print("❌ POOR: Consider using a different balancing method")

        print(f"{'=' * 80}\n")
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
        """Step 3: Data balancing with improved Optuna optimization"""
        print("\n⚖️  STEP 3: DATA BALANCING")
        print("-" * 40)

        start_time = time.time()

        try:
            balancer_name = DataBalancerFactory.get_available_balancers().get(
                self.config.BALANCING_METHOD, 'Unknown'
            )

            # Get balancer-specific Optuna settings
            balancer_settings = self.config.OPTUNA_BALANCER_SETTINGS.get(
                self.config.BALANCING_METHOD,
                {'trials': self.config.OPTUNA_TRIALS, 'timeout': self.config.OPTUNA_TIMEOUT}
            )

            # Use Optuna optimization if available and enabled
            if self.config.USE_OPTUNA_OPTIMIZATION and OPTUNA_AVAILABLE:
                print(f"Applying {balancer_name} balancing with Optuna optimization...")
                print(f"Optuna settings: {balancer_settings['trials']} trials, {balancer_settings['timeout']}s timeout")

                self.data_balancer = OptimizedDataBalancerFactory.create_optimized_balancer(
                    self.config.BALANCING_METHOD,
                    self.X_selected,  # Use selected features instead of original
                    self.y_selected,
                    n_trials=balancer_settings['trials'],
                    timeout=balancer_settings['timeout'],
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

            # Apply balancing to selected features
            self.X_balanced, self.y_balanced = self.data_balancer.fit_resample(
                self.X_selected, self.y_selected
            )

        except Exception as e:
            print(f"❌ Error in data balancing: {e}")
            print("🔄 Using original data without balancing...")
            self.X_balanced = self.X_selected
            self.y_balanced = self.y_selected

        self.execution_times['data_balancing'] = time.time() - start_time

        print(f"✅ Data balancing completed in {self.execution_times['data_balancing']:.2f} seconds")
        print(f"   Original distribution: {np.bincount(self.y_selected.astype(int))}")
        print(f"   Balanced distribution: {np.bincount(self.y_balanced.astype(int))}")

        # Balance improvement hesapla
        original_counts = np.bincount(self.y_selected.astype(int))
        balanced_counts = np.bincount(self.y_balanced.astype(int))

        if len(original_counts) >= 2 and len(balanced_counts) >= 2:
            original_ratio = min(original_counts) / max(original_counts)
            balanced_ratio = min(balanced_counts) / max(balanced_counts)
            improvement = balanced_ratio - original_ratio
            print(f"   Balance improvement: {improvement:.3f}")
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
            self.step_3_5_evaluate_synthetic_quality()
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

    def run_synthetic_quality_only(self):
        """
        Sadece sentetik veri kalitesini değerlendir (hızlı test için)
        """
        print("=" * 80)
        print("🔬 SYNTHETIC QUALITY EVALUATION ONLY")
        print("=" * 80)

        try:
            self.step_1_load_data()
            self.step_2_feature_selection()
            self.step_3_data_balancing()
            self.step_3_5_evaluate_synthetic_quality()

            print("\n" + "=" * 80)
            print("✅ EVALUATION COMPLETED!")
            print("=" * 80)

        except Exception as e:
            print(f"\n❌ Evaluation failed: {e}")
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




# Enhanced Statistical Analysis with Categorized Balancer Comparisons

class BalancerCategoryAnalyzer:
    """Analyze balancers by categories with statistical significance testing"""

    def __init__(self):
        # Define balancer categories
        self.balancer_categories = {
            'Traditional': {
                'SMOTE': ['SMOTE'],
                'ADASYN': ['ADASYN'],
                'Variants': ['Borderline SMOTE', 'SMOTE + Tomek Links']
            },
            'Undersampling': {
                'Cleaning': ['Tomek Links (Undersampling)']
            },
            'No_Balancing': {
                'Baseline': ['No Balancing']
            },
            'Mathematical': {
                'Interpolation': ['Quadratic Interpolation', 'Cubic Interpolation']
            },
            'Deep_Learning': {
                'GAN_Based': ['LSTM-GAN', 'GRU-GAN']
            }
        }

        # Color mapping for categories
        self.category_colors = {
            'Traditional': '#2E8B57',  # Sea Green
            'Undersampling': '#CD853F',  # Peru
            'No_Balancing': '#708090',  # Slate Gray
            'Mathematical': '#4169E1',  # Royal Blue
            'Deep_Learning': '#DC143C'  # Crimson
        }

    def categorize_balancer(self, balancer_name):
        """Categorize a balancer by its name"""
        for category, subcategories in self.balancer_categories.items():
            for subcat, balancers in subcategories.items():
                if balancer_name in balancers:
                    return category, subcat
        return 'Unknown', 'Unknown'

    def create_category_performance_matrix(self, df):
        """Create performance matrix by balancer categories"""

        # Add category information to dataframe
        df_with_cats = df.copy()
        df_with_cats['Category'] = df_with_cats['Balancer'].apply(
            lambda x: self.categorize_balancer(x)[0]
        )
        df_with_cats['Subcategory'] = df_with_cats['Balancer'].apply(
            lambda x: self.categorize_balancer(x)[1]
        )

        # Performance metrics to analyze
        metrics = ['Best_f1_score_mean', 'Best_accuracy_mean', 'Best_precision_mean', 'Best_recall_mean']
        available_metrics = [m for m in metrics if m in df.columns]

        # Create category performance summary
        category_performance = {}

        for category in self.balancer_categories.keys():
            cat_data = df_with_cats[df_with_cats['Category'] == category]
            if not cat_data.empty:
                category_performance[category] = {}
                for metric in available_metrics:
                    if metric in cat_data.columns:
                        category_performance[category][metric] = {
                            'mean': cat_data[metric].mean(),
                            'std': cat_data[metric].std(),
                            'count': len(cat_data),
                            'median': cat_data[metric].median(),
                            'min': cat_data[metric].min(),
                            'max': cat_data[metric].max()
                        }

        return category_performance, df_with_cats


def create_enhanced_statistical_visualizations(analyzer, df_summary):
    """Create comprehensive statistical visualizations with category analysis"""

    # Initialize category analyzer
    cat_analyzer = BalancerCategoryAnalyzer()
    category_performance, df_with_cats = cat_analyzer.create_category_performance_matrix(df_summary)

    # Create comprehensive statistical visualization
    fig = plt.figure(figsize=(28, 20))
    gs = plt.GridSpec(4, 5, figure=fig, hspace=0.3, wspace=0.3)

    # ================== SECTION 1: STATISTICAL SIGNIFICANCE HEATMAPS ==================

    # 1. Overall Statistical Significance Heatmap
    ax1 = plt.subplot(gs[0, 0:2])
    create_statistical_significance_heatmap(analyzer, ax1)

    # 2. Category vs Category Statistical Comparison
    ax2 = plt.subplot(gs[0, 2:4])
    create_category_comparison_heatmap(analyzer, df_with_cats, cat_analyzer, ax2)

    # 3. P-value Distribution
    ax3 = plt.subplot(gs[0, 4])
    create_pvalue_distribution(analyzer, ax3)

    # ================== SECTION 2: CATEGORY PERFORMANCE ANALYSIS ==================

    # 4. Category Performance Radar Chart
    ax4 = plt.subplot(gs[1, 0])
    create_category_radar_chart(category_performance, ax4)

    # 5. Category Performance Box Plot
    ax5 = plt.subplot(gs[1, 1:3])
    create_category_boxplot(df_with_cats, ax5)

    # 6. Traditional vs Modern Methods
    ax6 = plt.subplot(gs[1, 3:5])
    create_traditional_vs_modern_comparison(df_with_cats, cat_analyzer, ax6)

    # ================== SECTION 3: DETAILED BALANCER ANALYSIS ==================

    # 7. SMOTE Family Analysis
    ax7 = plt.subplot(gs[2, 0])
    create_smote_family_analysis(df_summary, ax7)

    # 8. GAN Methods Analysis
    ax8 = plt.subplot(gs[2, 1])
    create_gan_methods_analysis(df_summary, ax8)

    # 9. Mathematical Methods Analysis
    ax9 = plt.subplot(gs[2, 2])
    create_mathematical_methods_analysis(df_summary, ax9)

    # 10. Effect Size Analysis
    ax10 = plt.subplot(gs[2, 3:5])
    create_effect_size_analysis(analyzer, ax10)

    # ================== SECTION 4: COMPREHENSIVE COMPARISONS ==================

    # 11. Performance vs Computational Cost
    ax11 = plt.subplot(gs[3, 0:2])
    create_performance_cost_analysis(df_with_cats, cat_analyzer, ax11)

    # 12. Statistical Power Analysis
    ax12 = plt.subplot(gs[3, 2])
    create_statistical_power_analysis(analyzer, ax12)

    # 13. Winner Frequency Matrix
    ax13 = plt.subplot(gs[3, 3])
    create_winner_frequency_matrix(df_summary, ax13)

    # 14. Overall Recommendation Matrix
    ax14 = plt.subplot(gs[3, 4])
    create_recommendation_matrix(category_performance, cat_analyzer, ax14)

    plt.suptitle('ENHANCED STATISTICAL ANALYSIS\nBalancer Categories & Significance Testing',
                 fontsize=16, fontweight='bold', y=0.98)

    # Save enhanced statistical visualization
    timestamp = time.strftime("%Y%m%d_%H%M%S")
    plt.savefig(f'enhanced_statistical_analysis_{timestamp}.png',
                dpi=300, bbox_inches='tight', facecolor='white')
    plt.show()

    # Generate statistical summary report
    generate_statistical_summary_report(analyzer, category_performance, cat_analyzer, timestamp)


def create_statistical_significance_heatmap(analyzer, ax):
    """Create overall statistical significance heatmap"""
    try:
        if not analyzer.statistical_comparisons:
            ax.text(0.5, 0.5, 'No Statistical\nComparisons Available',
                    ha='center', va='center', transform=ax.transAxes,
                    fontsize=12, bbox=dict(boxstyle='round', facecolor='lightgray'))
            ax.set_title('Statistical Significance Heatmap')
            return

        # Extract all pairwise comparisons
        all_comparisons = {}
        all_balancers = set()

        for dataset, comparisons in analyzer.statistical_comparisons.items():
            for comp_name, comp_results in comparisons.items():
                balancer1, balancer2 = comp_name.split('_vs_')
                all_balancers.update([balancer1, balancer2])

                # Count significant results
                sig_count = 0
                total_count = 0
                for metric, result in comp_results.items():
                    if isinstance(result, dict) and 'significant' in result:
                        total_count += 1
                        if result['significant']:
                            sig_count += 1

                significance_rate = sig_count / total_count if total_count > 0 else 0
                all_comparisons[comp_name] = significance_rate

        # Create significance matrix
        balancer_list = sorted(list(all_balancers))
        n_balancers = len(balancer_list)

        if n_balancers > 1:
            sig_matrix = np.zeros((n_balancers, n_balancers))

            for i, bal1 in enumerate(balancer_list):
                for j, bal2 in enumerate(balancer_list):
                    if i != j:
                        comp_key1 = f"{bal1}_vs_{bal2}"
                        comp_key2 = f"{bal2}_vs_{bal1}"

                        if comp_key1 in all_comparisons:
                            sig_matrix[i, j] = all_comparisons[comp_key1]
                        elif comp_key2 in all_comparisons:
                            sig_matrix[i, j] = all_comparisons[comp_key2]

            # Create heatmap
            im = ax.imshow(sig_matrix, cmap='RdYlGn', vmin=0, vmax=1, aspect='auto')

            # Set labels
            ax.set_xticks(range(n_balancers))
            ax.set_yticks(range(n_balancers))
            ax.set_xticklabels([b[:8] for b in balancer_list], rotation=45, fontsize=10)
            ax.set_yticklabels([b[:8] for b in balancer_list], fontsize=10)

            # Add colorbar
            plt.colorbar(im, ax=ax, label='Significance Rate')

            # Add text annotations
            for i in range(n_balancers):
                for j in range(n_balancers):
                    if sig_matrix[i, j] > 0:
                        ax.text(j, i, f'{sig_matrix[i, j]:.2f}',
                                ha='center', va='center', fontweight='bold')

        ax.set_title('Statistical Significance Heatmap\n(Rate of Significant Differences)', fontweight='bold')

    except Exception as e:
        ax.text(0.5, 0.5, f'Significance Heatmap\nError: {str(e)[:30]}...',
                ha='center', va='center', transform=ax.transAxes)
        ax.set_title('Statistical Significance Heatmap')


def create_category_comparison_heatmap(analyzer, df_with_cats, cat_analyzer, ax):
    """Create category vs category performance heatmap"""
    try:
        # Calculate category performance
        categories = list(cat_analyzer.balancer_categories.keys())

        # Create category performance matrix
        cat_matrix = np.zeros((len(categories), len(categories)))
        cat_labels = []

        for i, cat1 in enumerate(categories):
            cat1_data = df_with_cats[df_with_cats['Category'] == cat1]

            for j, cat2 in enumerate(categories):
                cat2_data = df_with_cats[df_with_cats['Category'] == cat2]

                if not cat1_data.empty and not cat2_data.empty and 'Best_f1_score_mean' in df_with_cats.columns:
                    # Compare F1 scores between categories
                    f1_diff = cat1_data['Best_f1_score_mean'].mean() - cat2_data['Best_f1_score_mean'].mean()
                    cat_matrix[i, j] = f1_diff

        # Create heatmap
        im = ax.imshow(cat_matrix, cmap='RdBu_r', vmin=-0.1, vmax=0.1, aspect='auto')

        # Set labels
        short_cats = [cat.replace('_', '\n') for cat in categories]
        ax.set_xticks(range(len(categories)))
        ax.set_yticks(range(len(categories)))
        ax.set_xticklabels(short_cats, rotation=45, fontsize=9)
        ax.set_yticklabels(short_cats, fontsize=9)

        # Add colorbar
        plt.colorbar(im, ax=ax, label='F1-Score Difference')

        # Add text annotations
        for i in range(len(categories)):
            for j in range(len(categories)):
                if abs(cat_matrix[i, j]) > 0.001:
                    ax.text(j, i, f'{cat_matrix[i, j]:.3f}',
                            ha='center', va='center', fontweight='bold',
                            color='white' if abs(cat_matrix[i, j]) > 0.05 else 'black')

        ax.set_title('Category Performance\nComparison Matrix', fontweight='bold')

    except Exception as e:
        ax.text(0.5, 0.5, f'Category Comparison\nError: {str(e)[:20]}...',
                ha='center', va='center', transform=ax.transAxes)
        ax.set_title('Category Comparison Matrix')


def create_smote_family_analysis(df, ax):
    """Analyze SMOTE family performance"""
    try:
        smote_variants = ['SMOTE', 'ADASYN', 'Borderline SMOTE', 'SMOTE + Tomek Links']
        smote_data = df[df['Balancer'].isin(smote_variants)]

        if not smote_data.empty and 'Best_f1_score_mean' in smote_data.columns:
            # Create performance comparison
            perf_data = smote_data.groupby('Balancer')['Best_f1_score_mean'].agg(['mean', 'std']).reset_index()

            # Bar plot with error bars
            x_pos = range(len(perf_data))
            bars = ax.bar(x_pos, perf_data['mean'], yerr=perf_data['std'],
                          capsize=5, alpha=0.8, color=['#2E8B57', '#228B22', '#32CD32', '#90EE90'])

            ax.set_xticks(x_pos)
            ax.set_xticklabels([b[:10] for b in perf_data['Balancer']], rotation=45, fontsize=9)
            ax.set_ylabel('F1-Score')
            ax.set_title('SMOTE Family\nPerformance', fontweight='bold')

            # Add value labels
            for bar, mean_val in zip(bars, perf_data['mean']):
                ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.005,
                        f'{mean_val:.3f}', ha='center', va='bottom', fontsize=8)
        else:
            ax.text(0.5, 0.5, 'No SMOTE\nVariants Found', ha='center', va='center', transform=ax.transAxes)
            ax.set_title('SMOTE Family Analysis')

    except Exception as e:
        ax.text(0.5, 0.5, f'SMOTE Analysis\nError', ha='center', va='center', transform=ax.transAxes)
        ax.set_title('SMOTE Family Analysis')


def create_gan_methods_analysis(df, ax):
    """Analyze GAN-based methods"""
    try:
        gan_methods = ['LSTM-GAN', 'GRU-GAN']
        gan_data = df[df['Balancer'].isin(gan_methods)]

        if not gan_data.empty and 'Best_f1_score_mean' in gan_data.columns:
            # Compare GAN methods
            if len(gan_data) >= 2:
                gan_comparison = gan_data.groupby('Balancer').agg({
                    'Best_f1_score_mean': ['mean', 'std'],
                    'Execution_Time_Mean': 'mean'
                }).round(4)

                # Dual axis plot
                ax2 = ax.twinx()

                # F1 scores
                balancers = gan_comparison.index
                f1_means = gan_comparison[('Best_f1_score_mean', 'mean')]
                f1_stds = gan_comparison[('Best_f1_score_mean', 'std')]
                times = gan_comparison[('Execution_Time_Mean', 'mean')]

                x_pos = range(len(balancers))
                bars1 = ax.bar([x - 0.2 for x in x_pos], f1_means, width=0.4,
                               yerr=f1_stds, capsize=3, alpha=0.8, color='#DC143C', label='F1-Score')
                bars2 = ax2.bar([x + 0.2 for x in x_pos], times, width=0.4,
                                alpha=0.8, color='#FF6347', label='Time (s)')

                ax.set_xticks(x_pos)
                ax.set_xticklabels(balancers, fontsize=10)
                ax.set_ylabel('F1-Score', color='#DC143C')
                ax2.set_ylabel('Time (s)', color='#FF6347')
                ax.set_title('GAN Methods\nPerformance vs Time', fontweight='bold')

            else:
                # Single GAN method
                single_result = gan_data.iloc[0]
                ax.text(0.5, 0.7, f"{single_result['Balancer']}", ha='center', va='center',
                        transform=ax.transAxes, fontsize=12, fontweight='bold')
                ax.text(0.5, 0.5, f"F1: {single_result['Best_f1_score_mean']:.3f}",
                        ha='center', va='center', transform=ax.transAxes, fontsize=10)
                ax.text(0.5, 0.3, f"Time: {single_result.get('Execution_Time_Mean', 0):.1f}s",
                        ha='center', va='center', transform=ax.transAxes, fontsize=10)
                ax.set_title('GAN Methods Analysis')
        else:
            ax.text(0.5, 0.5, 'No GAN Methods\nFound or Tested', ha='center', va='center', transform=ax.transAxes)
            ax.set_title('GAN Methods Analysis')

    except Exception as e:
        ax.text(0.5, 0.5, f'GAN Analysis\nError', ha='center', va='center', transform=ax.transAxes)
        ax.set_title('GAN Methods Analysis')


def create_mathematical_methods_analysis(df, ax):
    """Analyze mathematical interpolation methods"""
    try:
        math_methods = ['Quadratic Interpolation', 'Cubic Interpolation']
        math_data = df[df['Balancer'].isin(math_methods)]

        if not math_data.empty and 'Best_f1_score_mean' in math_data.columns:
            # Performance comparison
            perf_comparison = math_data.groupby('Balancer').agg({
                'Best_f1_score_mean': ['mean', 'std'],
                'Best_precision_mean': 'mean',
                'Best_recall_mean': 'mean'
            }).round(4)

            # Radar-like comparison
            methods = perf_comparison.index
            metrics = ['F1', 'Precision', 'Recall']

            if len(methods) == 2:
                quad_data = []
                cubic_data = []

                for method in methods:
                    method_metrics = [
                        perf_comparison.loc[method, ('Best_f1_score_mean', 'mean')],
                        perf_comparison.loc[method, ('Best_precision_mean', 'mean')] if ('Best_precision_mean',
                                                                                         'mean') in perf_comparison.columns else 0,
                        perf_comparison.loc[method, ('Best_recall_mean', 'mean')] if ('Best_recall_mean',
                                                                                      'mean') in perf_comparison.columns else 0
                    ]

                    if 'Quadratic' in method:
                        quad_data = method_metrics
                    else:
                        cubic_data = method_metrics

                # Simple comparison plot
                x_pos = range(len(metrics))
                width = 0.35

                if quad_data:
                    ax.bar([x - width / 2 for x in x_pos], quad_data, width,
                           alpha=0.8, color='#4169E1', label='Quadratic')
                if cubic_data:
                    ax.bar([x + width / 2 for x in x_pos], cubic_data, width,
                           alpha=0.8, color='#1E90FF', label='Cubic')

                ax.set_xticks(x_pos)
                ax.set_xticklabels(metrics)
                ax.set_ylabel('Score')
                ax.set_title('Mathematical Methods\nComparison', fontweight='bold')
                ax.legend()
            else:
                # Single method
                single_result = math_data.iloc[0]
                ax.text(0.5, 0.7, f"{single_result['Balancer']}", ha='center', va='center',
                        transform=ax.transAxes, fontsize=11, fontweight='bold')
                ax.text(0.5, 0.5, f"F1: {single_result['Best_f1_score_mean']:.3f}",
                        ha='center', va='center', transform=ax.transAxes)
                ax.set_title('Mathematical Methods')
        else:
            ax.text(0.5, 0.5, 'No Mathematical\nMethods Found', ha='center', va='center', transform=ax.transAxes)
            ax.set_title('Mathematical Methods')

    except Exception as e:
        ax.text(0.5, 0.5, f'Math Analysis\nError', ha='center', va='center', transform=ax.transAxes)
        ax.set_title('Mathematical Methods Analysis')


def create_category_boxplot(df_with_cats, ax):
    """Create box plot comparing categories"""
    try:
        if 'Best_f1_score_mean' in df_with_cats.columns and 'Category' in df_with_cats.columns:
            import seaborn as sns

            # Create box plot
            sns.boxplot(data=df_with_cats, x='Category', y='Best_f1_score_mean', ax=ax)
            ax.set_xticklabels(ax.get_xticklabels(), rotation=45, fontsize=9)
            ax.set_ylabel('F1-Score')
            ax.set_xlabel('Balancer Category')
            ax.set_title('Performance Distribution\nby Category', fontweight='bold')

            # Add mean points
            category_means = df_with_cats.groupby('Category')['Best_f1_score_mean'].mean()
            for i, (cat, mean_val) in enumerate(category_means.items()):
                ax.plot(i, mean_val, 'ro', markersize=8, markerfacecolor='red', markeredgecolor='darkred')
                ax.text(i, mean_val + 0.01, f'{mean_val:.3f}', ha='center', va='bottom',
                        fontweight='bold', fontsize=8)
        else:
            ax.text(0.5, 0.5, 'Insufficient Data\nfor Category Boxplot',
                    ha='center', va='center', transform=ax.transAxes)
            ax.set_title('Category Performance Distribution')

    except Exception as e:
        ax.text(0.5, 0.5, f'Boxplot Error:\n{str(e)[:20]}...',
                ha='center', va='center', transform=ax.transAxes)
        ax.set_title('Category Performance Distribution')


def create_traditional_vs_modern_comparison(df_with_cats, cat_analyzer, ax):
    """Compare traditional vs modern methods"""
    try:
        # Define traditional vs modern
        traditional_cats = ['Traditional', 'Undersampling', 'No_Balancing']
        modern_cats = ['Mathematical', 'Deep_Learning']

        # Categorize data
        traditional_data = df_with_cats[df_with_cats['Category'].isin(traditional_cats)]
        modern_data = df_with_cats[df_with_cats['Category'].isin(modern_cats)]

        if not traditional_data.empty and not modern_data.empty and 'Best_f1_score_mean' in df_with_cats.columns:
            # Calculate statistics
            trad_stats = {
                'F1_Mean': traditional_data['Best_f1_score_mean'].mean(),
                'F1_Std': traditional_data['Best_f1_score_mean'].std(),
                'Time_Mean': traditional_data[
                    'Execution_Time_Mean'].mean() if 'Execution_Time_Mean' in traditional_data.columns else 0,
                'Count': len(traditional_data)
            }

            modern_stats = {
                'F1_Mean': modern_data['Best_f1_score_mean'].mean(),
                'F1_Std': modern_data['Best_f1_score_mean'].std(),
                'Time_Mean': modern_data[
                    'Execution_Time_Mean'].mean() if 'Execution_Time_Mean' in modern_data.columns else 0,
                'Count': len(modern_data)
            }

            # Create comparison plot
            categories = ['Traditional\nMethods', 'Modern\nMethods']
            f1_means = [trad_stats['F1_Mean'], modern_stats['F1_Mean']]
            f1_stds = [trad_stats['F1_Std'], modern_stats['F1_Std']]
            times = [trad_stats['Time_Mean'], modern_stats['Time_Mean']]

            # Dual y-axis plot
            ax2 = ax.twinx()

            x_pos = range(len(categories))
            bars1 = ax.bar([x - 0.2 for x in x_pos], f1_means, width=0.4,
                           yerr=f1_stds, capsize=5, alpha=0.8, color=['#2E8B57', '#DC143C'],
                           label='F1-Score')

            bars2 = ax2.bar([x + 0.2 for x in x_pos], times, width=0.4,
                            alpha=0.6, color=['#90EE90', '#FFB6C1'], label='Avg Time')

            ax.set_xticks(x_pos)
            ax.set_xticklabels(categories)
            ax.set_ylabel('F1-Score', color='black')
            ax2.set_ylabel('Time (seconds)', color='gray')
            ax.set_title('Traditional vs Modern\nMethods Comparison', fontweight='bold')

            # Add value labels
            for i, (f1, time_val) in enumerate(zip(f1_means, times)):
                ax.text(i - 0.2, f1 + 0.01, f'{f1:.3f}', ha='center', va='bottom', fontweight='bold')
                ax2.text(i + 0.2, time_val + time_val * 0.05, f'{time_val:.1f}s', ha='center', va='bottom')

            # Statistical test
            try:
                from scipy.stats import mannwhitneyu
                trad_f1_values = traditional_data['Best_f1_score_mean'].values
                modern_f1_values = modern_data['Best_f1_score_mean'].values

                if len(trad_f1_values) > 1 and len(modern_f1_values) > 1:
                    statistic, p_value = mannwhitneyu(trad_f1_values, modern_f1_values, alternative='two-sided')

                    significance = "***" if p_value < 0.001 else "**" if p_value < 0.01 else "*" if p_value < 0.05 else "ns"
                    ax.text(0.5, 0.9, f'Mann-Whitney U: p={p_value:.4f} {significance}',
                            transform=ax.transAxes, ha='center', fontsize=9,
                            bbox=dict(boxstyle='round', facecolor='lightyellow', alpha=0.8))
            except:
                pass

        else:
            ax.text(0.5, 0.5, 'Insufficient Data\nfor Traditional vs Modern',
                    ha='center', va='center', transform=ax.transAxes)
            ax.set_title('Traditional vs Modern Methods')

    except Exception as e:
        ax.text(0.5, 0.5, f'Comparison Error:\n{str(e)[:15]}...',
                ha='center', va='center', transform=ax.transAxes)
        ax.set_title('Traditional vs Modern Methods')


def create_effect_size_analysis(analyzer, ax):
    """Analyze effect sizes of statistical comparisons"""
    try:
        if not analyzer.statistical_comparisons:
            ax.text(0.5, 0.5, 'No Effect Size\nData Available',
                    ha='center', va='center', transform=ax.transAxes)
            ax.set_title('Effect Size Analysis')
            return

        # Collect effect sizes
        effect_sizes = []
        comparison_labels = []

        for dataset, comparisons in analyzer.statistical_comparisons.items():
            for comp_name, comp_results in comparisons.items():
                for metric, result in comp_results.items():
                    if isinstance(result, dict) and 'effect_size' in result:
                        effect_sizes.append(result['effect_size'])
                        comparison_labels.append(
                            f"{comp_name.split('_vs_')[0][:8]} vs {comp_name.split('_vs_')[1][:8]}")

        if effect_sizes:
            # Create effect size distribution
            bins = [0, 0.2, 0.5, 0.8, float('inf')]
            labels = ['Small\n(0-0.2)', 'Medium\n(0.2-0.5)', 'Large\n(0.5-0.8)', 'Very Large\n(>0.8)']
            colors = ['#98FB98', '#FFD700', '#FFA500', '#FF6347']

            # Count effect sizes in each category
            counts = []
            for i in range(len(bins) - 1):
                count = sum(1 for es in effect_sizes if bins[i] <= es < bins[i + 1])
                counts.append(count)

            # Create pie chart
            if sum(counts) > 0:
                wedges, texts, autotexts = ax.pie(counts, labels=labels, colors=colors,
                                                  autopct='%1.1f%%', startangle=90)
                ax.set_title('Effect Size Distribution\n(Cohen\'s d)', fontweight='bold')

                # Add summary statistics
                if effect_sizes:
                    mean_effect = np.mean(effect_sizes)
                    median_effect = np.median(effect_sizes)
                    ax.text(0.02, 0.98, f'Mean: {mean_effect:.3f}\nMedian: {median_effect:.3f}',
                            transform=ax.transAxes, fontsize=9, verticalalignment='top',
                            bbox=dict(boxstyle='round', facecolor='white', alpha=0.8))
            else:
                ax.text(0.5, 0.5, 'No Valid\nEffect Sizes', ha='center', va='center', transform=ax.transAxes)
        else:
            ax.text(0.5, 0.5, 'No Effect Size\nData Found', ha='center', va='center', transform=ax.transAxes)

        ax.set_title('Effect Size Analysis')

    except Exception as e:
        ax.text(0.5, 0.5, f'Effect Size\nError: {str(e)[:15]}...',
                ha='center', va='center', transform=ax.transAxes)
        ax.set_title('Effect Size Analysis')


def create_pvalue_distribution(analyzer, ax):
    """Create p-value distribution histogram"""
    try:
        if not analyzer.statistical_comparisons:
            ax.text(0.5, 0.5, 'No P-values\nAvailable', ha='center', va='center', transform=ax.transAxes)
            ax.set_title('P-value Distribution')
            return

        # Collect p-values
        p_values = []
        for dataset, comparisons in analyzer.statistical_comparisons.items():
            for comp_name, comp_results in comparisons.items():
                for metric, result in comp_results.items():
                    if isinstance(result, dict) and 'p_value' in result:
                        p_values.append(result['p_value'])

        if p_values:
            # Create histogram
            ax.hist(p_values, bins=20, alpha=0.7, color='skyblue', edgecolor='black')
            ax.axvline(x=0.05, color='red', linestyle='--', linewidth=2, label='α = 0.05')
            ax.axvline(x=0.01, color='darkred', linestyle='--', linewidth=2, label='α = 0.01')

            ax.set_xlabel('P-value')
            ax.set_ylabel('Frequency')
            ax.set_title('P-value Distribution', fontweight='bold')
            ax.legend()

            # Add statistics
            significant_count = sum(1 for p in p_values if p < 0.05)
            total_count = len(p_values)
            sig_rate = (significant_count / total_count) * 100

            ax.text(0.98, 0.98, f'Significant: {significant_count}/{total_count}\n({sig_rate:.1f}%)',
                    transform=ax.transAxes, fontsize=9, verticalalignment='top',
                    horizontalalignment='right',
                    bbox=dict(boxstyle='round', facecolor='lightyellow', alpha=0.8))
        else:
            ax.text(0.5, 0.5, 'No P-values\nFound', ha='center', va='center', transform=ax.transAxes)

    except Exception as e:
        ax.text(0.5, 0.5, f'P-value Error:\n{str(e)[:15]}...',
                ha='center', va='center', transform=ax.transAxes)
        ax.set_title('P-value Distribution')


def create_performance_cost_analysis(df_with_cats, cat_analyzer, ax):
    """Create performance vs computational cost analysis"""
    try:
        if 'Best_f1_score_mean' in df_with_cats.columns and 'Category' in df_with_cats.columns:
            # Calculate category averages
            cat_summary = df_with_cats.groupby('Category').agg({
                'Best_f1_score_mean': 'mean',
                'Execution_Time_Mean': 'mean'
            }).reset_index()

            # Create scatter plot
            for i, row in cat_summary.iterrows():
                category = row['Category']
                color = cat_analyzer.category_colors.get(category, '#808080')

                ax.scatter(row['Execution_Time_Mean'], row['Best_f1_score_mean'],
                           s=200, c=color, alpha=0.8, edgecolors='black', linewidth=2)
                ax.annotate(category.replace('_', '\n'),
                            (row['Execution_Time_Mean'], row['Best_f1_score_mean']),
                            xytext=(5, 5), textcoords='offset points', fontsize=9)

            ax.set_xlabel('Average Execution Time (seconds)')
            ax.set_ylabel('Average F1-Score')
            ax.set_title('Performance vs Computational Cost\nby Category', fontweight='bold')
            ax.grid(True, alpha=0.3)

            # Add efficiency frontier
            if len(cat_summary) > 1:
                # Simple efficiency analysis
                efficiency = cat_summary['Best_f1_score_mean'] / (cat_summary['Execution_Time_Mean'] + 1)
                best_efficiency_idx = efficiency.idxmax()
                best_category = cat_summary.loc[best_efficiency_idx, 'Category']

                ax.annotate(f'Most Efficient:\n{best_category}',
                            xy=(cat_summary.loc[best_efficiency_idx, 'Execution_Time_Mean'],
                                cat_summary.loc[best_efficiency_idx, 'Best_f1_score_mean']),
                            xytext=(20, 20), textcoords='offset points',
                            bbox=dict(boxstyle='round', facecolor='gold', alpha=0.8),
                            arrowprops=dict(arrowstyle='->', color='black'))
        else:
            ax.text(0.5, 0.5, 'Insufficient Data\nfor Cost Analysis',
                    ha='center', va='center', transform=ax.transAxes)

        ax.set_title('Performance vs Cost Analysis')

    except Exception as e:
        ax.text(0.5, 0.5, f'Cost Analysis\nError: {str(e)[:15]}...',
                ha='center', va='center', transform=ax.transAxes)
        ax.set_title('Performance vs Cost Analysis')


def create_statistical_power_analysis(analyzer, ax):
    """Analyze statistical power of comparisons"""
    try:
        if not analyzer.statistical_comparisons:
            ax.text(0.5, 0.5, 'No Statistical\nPower Data', ha='center', va='center', transform=ax.transAxes)
            ax.set_title('Statistical Power Analysis')
            return

        # Calculate power metrics
        total_tests = 0
        significant_tests = 0
        large_effect_tests = 0

        effect_sizes = []
        p_values = []

        for dataset, comparisons in analyzer.statistical_comparisons.items():
            for comp_name, comp_results in comparisons.items():
                for metric, result in comp_results.items():
                    if isinstance(result, dict) and 'p_value' in result and 'effect_size' in result:
                        total_tests += 1
                        p_values.append(result['p_value'])
                        effect_sizes.append(result['effect_size'])

                        if result['significant']:
                            significant_tests += 1
                        if result['effect_size'] > 0.8:  # Large effect
                            large_effect_tests += 1

        if total_tests > 0:
            # Create power analysis summary
            power_metrics = {
                'Detection Rate': (significant_tests / total_tests) * 100,
                'Large Effect Rate': (large_effect_tests / total_tests) * 100,
                'Type II Error Rate': ((total_tests - significant_tests) / total_tests) * 100
            }

            # Create bar chart
            metrics = list(power_metrics.keys())
            values = list(power_metrics.values())
            colors = ['#32CD32', '#FFD700', '#FF6347']

            bars = ax.bar(metrics, values, color=colors, alpha=0.8)
            ax.set_ylabel('Percentage (%)')
            ax.set_title('Statistical Power Analysis', fontweight='bold')
            ax.tick_params(axis='x', rotation=45)

            # Add value labels
            for bar, value in zip(bars, values):
                ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 1,
                        f'{value:.1f}%', ha='center', va='bottom', fontweight='bold')

            # Add summary text
            ax.text(0.02, 0.98, f'Total Tests: {total_tests}\nSignificant: {significant_tests}',
                    transform=ax.transAxes, fontsize=9, verticalalignment='top',
                    bbox=dict(boxstyle='round', facecolor='lightblue', alpha=0.8))
        else:
            ax.text(0.5, 0.5, 'No Power\nData Available', ha='center', va='center', transform=ax.transAxes)

    except Exception as e:
        ax.text(0.5, 0.5, f'Power Analysis\nError: {str(e)[:15]}...',
                ha='center', va='center', transform=ax.transAxes)
        ax.set_title('Statistical Power Analysis')


def create_winner_frequency_matrix(df, ax):
    """Create matrix showing which balancer wins most often per dataset"""
    try:
        if 'Dataset' in df.columns and 'Balancer' in df.columns and 'Best_f1_score_mean' in df.columns:
            # Find best balancer per dataset
            best_per_dataset = df.loc[df.groupby('Dataset')['Best_f1_score_mean'].idxmax()]

            # Create winner frequency matrix
            datasets = df['Dataset'].unique()
            balancers = df['Balancer'].unique()

            winner_matrix = np.zeros((len(datasets), len(balancers)))

            for i, dataset in enumerate(datasets):
                dataset_best = best_per_dataset[best_per_dataset['Dataset'] == dataset]
                if not dataset_best.empty:
                    best_balancer = dataset_best.iloc[0]['Balancer']
                    j = list(balancers).index(best_balancer)
                    winner_matrix[i, j] = 1

            # Create heatmap
            im = ax.imshow(winner_matrix, cmap='YlOrRd', aspect='auto')

            # Set labels
            ax.set_xticks(range(len(balancers)))
            ax.set_yticks(range(len(datasets)))
            ax.set_xticklabels([b[:8] for b in balancers], rotation=45, fontsize=9)
            ax.set_yticklabels([d[:10] for d in datasets], fontsize=9)

            # Add winner marks
            for i in range(len(datasets)):
                for j in range(len(balancers)):
                    if winner_matrix[i, j] == 1:
                        ax.text(j, i, '★', ha='center', va='center',
                                color='white', fontsize=16, fontweight='bold')

            ax.set_title('Winner Frequency Matrix\n(★ = Best for Dataset)', fontweight='bold')

        else:
            ax.text(0.5, 0.5, 'Insufficient Data\nfor Winner Matrix',
                    ha='center', va='center', transform=ax.transAxes)

        ax.set_title('Winner Frequency Matrix')

    except Exception as e:
        ax.text(0.5, 0.5, f'Winner Matrix\nError: {str(e)[:15]}...',
                ha='center', va='center', transform=ax.transAxes)
        ax.set_title('Winner Frequency Matrix')


def create_recommendation_matrix(category_performance, cat_analyzer, ax):
    """Create recommendation matrix based on different criteria"""
    try:
        if not category_performance:
            ax.text(0.5, 0.5, 'No Category\nPerformance Data',
                    ha='center', va='center', transform=ax.transAxes)
            ax.set_title('Recommendation Matrix')
            return

        # Define recommendation criteria
        criteria = ['Accuracy', 'Speed', 'Stability', 'Innovation']
        categories = list(category_performance.keys())

        # Create recommendation scores (normalized 0-1)
        rec_matrix = np.zeros((len(criteria), len(categories)))

        for j, category in enumerate(categories):
            cat_data = category_performance[category]

            # Accuracy score
            if 'accuracy_mean' in cat_data:
                rec_matrix[0, j] = cat_data['accuracy_mean']

            # Speed score (inverse of time - placeholder)
            rec_matrix[1, j] = 0.7 if category == 'Traditional' else 0.3 if category == 'Deep_Learning' else 0.5

            # Stability score (inverse of std)
            if 'f1_score_std' in cat_data and cat_data['f1_score_std'] > 0:
                rec_matrix[2, j] = 1 / (1 + cat_data['f1_score_std'])
            else:
                rec_matrix[2, j] = 0.5

            # Innovation score
            innovation_scores = {
                'Deep_Learning': 1.0,
                'Mathematical': 0.8,
                'Traditional': 0.4,
                'No_Balancing': 0.0,
                'Undersampling': 0.3
            }
            rec_matrix[3, j] = innovation_scores.get(category, 0.5)

        # Normalize each criterion to 0-1
        for i in range(len(criteria)):
            row_max = rec_matrix[i, :].max()
            row_min = rec_matrix[i, :].min()
            if row_max > row_min:
                rec_matrix[i, :] = (rec_matrix[i, :] - row_min) / (row_max - row_min)

        # Create heatmap
        im = ax.imshow(rec_matrix, cmap='RdYlGn', aspect='auto', vmin=0, vmax=1)

        # Set labels
        ax.set_xticks(range(len(categories)))
        ax.set_yticks(range(len(criteria)))
        ax.set_xticklabels([c.replace('_', '\n') for c in categories], fontsize=9)
        ax.set_yticklabels(criteria, fontsize=10)

        # Add value annotations
        for i in range(len(criteria)):
            for j in range(len(categories)):
                ax.text(j, i, f'{rec_matrix[i, j]:.2f}',
                        ha='center', va='center', fontweight='bold',
                        color='white' if rec_matrix[i, j] > 0.5 else 'black')

        ax.set_title('Recommendation Matrix\n(Higher = Better)', fontweight='bold')

        # Add colorbar
        plt.colorbar(im, ax=ax, label='Recommendation Score')

    except Exception as e:
        ax.text(0.5, 0.5, f'Recommendation\nError: {str(e)[:15]}...',
                ha='center', va='center', transform=ax.transAxes)
        ax.set_title('Recommendation Matrix')


def create_category_radar_chart(category_performance, ax):
    """Create radar chart for category performance"""
    try:
        # This is a simplified radar chart representation
        # In practice, you might want to use a specialized radar chart library

        if not category_performance:
            ax.text(0.5, 0.5, 'No Category\nData Available',
                    ha='center', va='center', transform=ax.transAxes)
            ax.set_title('Category Radar Chart')
            return

        # Extract categories and metrics
        categories = list(category_performance.keys())

        # For simplicity, create a bar chart representation
        metrics = ['f1_score_mean', 'accuracy_mean', 'precision_mean']

        category_scores = []
        category_names = []

        for category in categories:
            cat_data = category_performance[category]

            # Calculate composite score
            score = 0
            count = 0
            for metric in metrics:
                metric_key = metric.replace('_score', '').replace('_', '')
                if f'{metric_key}_mean' in cat_data:
                    score += cat_data[f'{metric_key}_mean']
                    count += 1

            if count > 0:
                category_scores.append(score / count)
                category_names.append(category.replace('_', '\n'))

        if category_scores:
            # Create horizontal bar chart as radar substitute
            y_pos = range(len(category_names))
            bars = ax.barh(y_pos, category_scores, alpha=0.8)

            # Color bars by category
            colors = ['#2E8B57', '#CD853F', '#708090', '#4169E1', '#DC143C']
            for i, bar in enumerate(bars):
                bar.set_color(colors[i % len(colors)])

            ax.set_yticks(y_pos)
            ax.set_yticklabels(category_names, fontsize=9)
            ax.set_xlabel('Composite Score')
            ax.set_title('Category Performance\n(Radar-style)', fontweight='bold')

            # Add value labels
            for i, (bar, score) in enumerate(zip(bars, category_scores)):
                ax.text(score + 0.01, bar.get_y() + bar.get_height() / 2,
                        f'{score:.3f}', va='center', fontweight='bold')
        else:
            ax.text(0.5, 0.5, 'No Valid\nCategory Scores', ha='center', va='center', transform=ax.transAxes)

    except Exception as e:
        ax.text(0.5, 0.5, f'Radar Chart\nError: {str(e)[:15]}...',
                ha='center', va='center', transform=ax.transAxes)
        ax.set_title('Category Performance Radar')


def generate_statistical_summary_report(analyzer, category_performance, cat_analyzer, timestamp):
    """Generate comprehensive statistical summary report"""

    try:
        filename = f"enhanced_statistical_report_{timestamp}.txt"

        with open(filename, 'w', encoding='utf-8') as f:
            f.write("ENHANCED STATISTICAL ANALYSIS REPORT\n")
            f.write("=" * 50 + "\n\n")

            # 1. Executive Summary
            f.write("1. EXECUTIVE SUMMARY\n")
            f.write("-" * 20 + "\n")

            if analyzer.statistical_comparisons:
                total_comparisons = 0
                significant_comparisons = 0

                for dataset, comparisons in analyzer.statistical_comparisons.items():
                    for comp_name, comp_results in comparisons.items():
                        for metric, result in comp_results.items():
                            if isinstance(result, dict) and 'p_value' in result:
                                total_comparisons += 1
                                if result['significant']:
                                    significant_comparisons += 1

                sig_rate = (significant_comparisons / total_comparisons * 100) if total_comparisons > 0 else 0
                f.write(f"• Total statistical tests: {total_comparisons}\n")
                f.write(f"• Significant differences: {significant_comparisons} ({sig_rate:.1f}%)\n")

            # 2. Category Performance Summary
            f.write(f"\n2. CATEGORY PERFORMANCE SUMMARY\n")
            f.write("-" * 30 + "\n")

            if category_performance:
                for category, perf_data in category_performance.items():
                    f.write(f"\n{category.replace('_', ' ').upper()}:\n")

                    if 'f1_score_mean' in perf_data:
                        f1_data = perf_data['f1_score_mean']
                        f.write(f"  F1-Score: {f1_data['mean']:.4f} ± {f1_data['std']:.4f}\n")
                        f.write(f"  Range: {f1_data['min']:.4f} - {f1_data['max']:.4f}\n")
                        f.write(f"  Sample size: {f1_data['count']}\n")

            # 3. Statistical Significance Details
            f.write(f"\n3. STATISTICAL SIGNIFICANCE DETAILS\n")
            f.write("-" * 35 + "\n")

            if analyzer.statistical_comparisons:
                for dataset_name, comparisons in analyzer.statistical_comparisons.items():
                    f.write(f"\nDataset: {dataset_name}\n")

                    for comp_name, comp_results in comparisons.items():
                        f.write(f"  {comp_name}:\n")

                        for metric, result in comp_results.items():
                            if isinstance(result, dict) and 'p_value' in result:
                                sig_marker = "***" if result['p_value'] < 0.001 else "**" if result[
                                                                                                 'p_value'] < 0.01 else "*" if \
                                result['p_value'] < 0.05 else "ns"
                                f.write(
                                    f"    {metric}: p={result['p_value']:.4f} {sig_marker}, effect={result.get('effect_size', 0):.3f}\n")

            # 4. Recommendations
            f.write(f"\n4. RECOMMENDATIONS BY USE CASE\n")
            f.write("-" * 30 + "\n")

            # Find best category for different criteria
            if category_performance:
                best_accuracy = max(category_performance.items(),
                                    key=lambda x: x[1].get('accuracy_mean', {}).get('mean', 0))
                f.write(f"• Best for Accuracy: {best_accuracy[0].replace('_', ' ')}\n")

                # Most stable (lowest std)
                stability_scores = {}
                for cat, perf in category_performance.items():
                    if 'f1_score_mean' in perf and 'std' in perf['f1_score_mean']:
                        stability_scores[cat] = perf['f1_score_mean']['std']

                if stability_scores:
                    most_stable = min(stability_scores.items(), key=lambda x: x[1])
                    f.write(f"• Most Stable: {most_stable[0].replace('_', ' ')}\n")

            f.write(f"\nGenerated: {time.strftime('%Y-%m-%d %H:%M:%S')}\n")

        print(f"📋 Statistical summary report saved: {filename}")

    except Exception as e:
        print(f"⚠️ Could not generate statistical report: {e}")



try:
    import optuna
    from optuna.samplers import TPESampler
    OPTUNA_AVAILABLE = True
except ImportError:
    print("Optuna not available. Hyperparameter optimization will be disabled.")
    OPTUNA_AVAILABLE = False


# OptunaBalancerOptimizer sınıfındaki _get_hyperparameters metodunu güncelleyin

class OptunaBalancerOptimizer:
    """Optuna-based hyperparameter optimization for data balancers"""

    def __init__(self, X, y, balancer_type, n_trials=50, timeout=300, verbose=False):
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
        """Get hyperparameters to optimize based on balancer type - FIXED VERSION"""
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

        elif self.balancer_type == 2:  # Quadratic Interpolation - FIX
            # Interpolation balancer'lar için optimize edilebilir parametreler ekliyoruz
            params.update({
                'interpolation_method': 'quadratic',  # Sabit
                # Ek parametreler ekleyebiliriz (örneğin noise level, smoothing factor vb.)
                # Şimdilik interpolation method'u sabit tutuyoruz
            })
            # Eğer optimize edilecek parametre yoksa, en azından random_state'i farklılaştır
            params['random_state'] = trial.suggest_int('random_state', 40, 45)

        elif self.balancer_type == 3:  # Cubic Interpolation - FIX
            params.update({
                'interpolation_method': 'cubic',  # Sabit
            })
            params['random_state'] = trial.suggest_int('random_state', 40, 45)

        elif self.balancer_type == 4:  # No Balancing - FIX
            # No balancing için optimize edilecek bir şey yok, sadece random_state
            params['random_state'] = trial.suggest_int('random_state', 40, 45)

        elif self.balancer_type == 5:  # LSTM-GAN - FIX
            if TF_AVAILABLE:
                params.update({
                    'epochs': trial.suggest_int('epochs', 5, 30),  # Reduced range
                    'batch_size': trial.suggest_categorical('batch_size', [1, 2]),  # Simplified
                    'learning_rate': trial.suggest_float('learning_rate', 1e-4, 1e-2, log=True),
                    'interpolation_method': trial.suggest_categorical('interpolation_method', ['linear', 'quadratic'])
                })
            else:
                # TensorFlow yoksa default parametreler
                params.update({
                    'epochs': 10,
                    'batch_size': 1,
                    'learning_rate': 0.002,
                    'interpolation_method': 'linear'
                })

        elif self.balancer_type == 6:  # GRU-GAN - FIX
            if TF_AVAILABLE:
                params.update({
                    'epochs': trial.suggest_int('epochs', 5, 30),
                    'batch_size': trial.suggest_categorical('batch_size', [1, 2]),
                    'learning_rate': trial.suggest_float('learning_rate', 1e-4, 1e-2, log=True),
                    'interpolation_method': trial.suggest_categorical('interpolation_method', ['linear', 'quadratic'])
                })
            else:
                params.update({
                    'epochs': 10,
                    'batch_size': 1,
                    'learning_rate': 0.002,
                    'interpolation_method': 'linear'
                })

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

        else:
            # Bilinmeyen balancer ID için default parametreler
            if self.verbose:
                print(f"Warning: Unknown balancer_type {self.balancer_type}, using default params")
            params['random_state'] = trial.suggest_int('random_state', 40, 45)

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

        except Exception as e:
            if self.verbose:
                print(f"Evaluation error: {e}")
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
            sampler=optuna.samplers.TPESampler(seed=42),
            study_name=study_name
        )

        # Optimize
        try:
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

        except Exception as e:
            if self.verbose:
                print(f"Optimization failed: {e}")
            # Fallback to default parameters
            self.best_params = {'random_state': 42}
            self.best_score = 0.0

        return self.best_params, self.best_score

    def get_optimized_balancer(self):
        """Get balancer with optimized parameters"""
        if self.best_params is None:
            raise ValueError("Optimization not run yet. Call optimize() first.")

        return DataBalancerFactory.create_balancer(self.balancer_type, **self.best_params)


# OptimizedDataBalancerFactory'yi de güncelleyin
class OptimizedDataBalancerFactory:
    """Enhanced factory with Optuna optimization"""

    @classmethod
    def create_optimized_balancer(cls, balancer_id, X, y, n_trials=20, timeout=120, verbose=False, **kwargs):
        """Create balancer with Optuna-optimized hyperparameters - FIXED VERSION"""

        if not OPTUNA_AVAILABLE:
            if verbose:
                print("Optuna not available. Using default parameters.")
            return DataBalancerFactory.create_balancer(balancer_id, **kwargs)

        # Skip optimization for certain balancers that don't benefit much
        skip_optimization_ids = [4]  # No balancing

        if balancer_id in skip_optimization_ids:
            if verbose:
                print(f"Skipping optimization for balancer {balancer_id} (not beneficial)")
            return DataBalancerFactory.create_balancer(balancer_id, **kwargs)

        try:
            if verbose:
                print(f"Optimizing balancer {balancer_id} with Optuna...")

            # Run optimization with reduced trials for faster execution
            optimizer = OptunaBalancerOptimizer(
                X, y, balancer_id,
                n_trials=min(n_trials, 15),  # Limit trials for interpolation methods
                timeout=timeout,
                verbose=verbose
            )

            best_params, best_score = optimizer.optimize()

            # Merge with any additional kwargs
            final_params = {**best_params, **kwargs}

            if verbose:
                print(f"Using optimized parameters: {final_params}")
                print(f"Optimization score: {best_score:.4f}")

            return DataBalancerFactory.create_balancer(balancer_id, **final_params)

        except Exception as e:
            if verbose:
                print(f"Optimization failed for balancer {balancer_id}: {e}")
                print("Falling back to default parameters.")
            return DataBalancerFactory.create_balancer(balancer_id, **kwargs)


def initialize_complete_classifier_analysis():
    """Tüm classifier analysis metodlarını EnhancedResultManager'a ekle"""




# EnhancedComprehensiveExperimentRunner'a entegrasyon
def integrate_classifier_analysis_to_experiment_runner():
    """EnhancedComprehensiveExperimentRunner'ın generate_enhanced_comprehensive_report metodunu güncelle"""

    # Orijinal metodu sakla
    original_method = EnhancedComprehensiveExperimentRunner.generate_enhanced_comprehensive_report

    def enhanced_generate_enhanced_comprehensive_report_with_classifier_analysis(self, total_execution_time):
        """Enhanced comprehensive experiment report with detailed classifier analysis"""

        print("\n📊 Starting enhanced comprehensive report generation...")

        # Orijinal rapor oluşturma işlemlerini çalıştır
        if original_method:
            try:
                original_method(self, total_execution_time)
            except Exception as e:
                print(f"⚠️ Original report generation had issues: {e}")
                print("🔄 Continuing with classifier analysis...")

        # Classifier analysis sistem kontrolü
        if not hasattr(self.result_manager, 'create_classifier_comprehensive_analysis'):
            print("⚠️ Classifier analysis system not initialized!")
            print("🔧 Initializing now...")
            initialize_complete_classifier_analysis()

        # Classifier-specific comprehensive analysis ekle
        print("\n🔬 Creating detailed classifier-specific comprehensive analysis...")
        try:
            self.result_manager.create_classifier_comprehensive_analysis(self)

            print(f"\n🎉 ENHANCED COMPREHENSIVE ANALYSIS WITH DETAILED CLASSIFIER ANALYSIS COMPLETED!")
            print(f"📁 All results saved to: {self.result_manager.session_dir}")

            # Dosya özeti
            print("\n📋 Generated Files Summary:")
            print("   🖼️ General Analysis:")
            print("      • 8 PNG general analyses in png_analyses/")
            print("      • General evaluation reports in general_evaluation/")

            print("   📊 Per-Classifier Analysis:")
            for model_dir in self.result_manager.session_dir.glob("*/"):
                if model_dir.is_dir() and model_dir.name not in ['png_analyses', 'general_evaluation',
                                                                 'classifier_comparison', 'optuna_params']:
                    print(f"      • {model_dir.name.upper()}:")
                    print(f"        - {model_dir.name}_comprehensive_results.csv")
                    print(f"        - {model_dir.name}_optuna_parameters.json/.csv")
                    print(f"        - {model_dir.name}_performance_report.txt")
                    print(f"        - 6 PNG analyses in comprehensive_analysis/")

            print("   🔄 Classifier Comparison:")
            print("      • classifier_comparison.png")
            print("      • classifier_comparison_summary.csv")
            print("      • classifier_comparison_report.txt")

            # Hızlı erişim önerileri
            print(f"\n💡 Quick Access Tips:")
            print(f"   📋 For executive summary: general_evaluation/enhanced_executive_summary.txt")
            print(f"   📊 For model comparison: classifier_comparison/classifier_comparison_report.txt")
            print(f"   🎯 For best model details: Check highest-scoring classifier folder")

        except Exception as e:
            print(f"❌ Classifier analysis failed: {e}")
            import traceback
            traceback.print_exc()
            print("🔄 Original analysis still available")

    # Metodu değiştir
    EnhancedComprehensiveExperimentRunner.generate_enhanced_comprehensive_report = enhanced_generate_enhanced_comprehensive_report_with_classifier_analysis

    print("✅ EnhancedComprehensiveExperimentRunner updated with classifier analysis integration")



# Mevcut kodunuzun sonuna bu fonksiyonları ekleyin

# Part 1: Enhanced run_ultimate_comprehensive_analysis fonksiyonu


def run_ultimate_comprehensive_analysis():
    """Ultimate analiz - Enhanced özelliklerle güncellenmiş versiyon"""

    print("🚀 ULTIMATE COMPREHENSIVE ANALYSIS WITH DETAILED CLASSIFIER ANALYSIS")
    print("=" * 80)

    # Classifier analysis sistemini initialize et
    initialize_complete_classifier_analysis()

    # ExperimentRunner'ı güncelle
    integrate_classifier_analysis_to_experiment_runner()
    integrate_optuna_and_resource_fixes()
    # Mevcut veri setlerini test et
    available_datasets = []
    dataset_ids = [1, 2, 3, 4, 5, 6, 7]

    for dataset_id in dataset_ids:
        try:
            loader = DataLoaderFactory.create_loader(dataset_id)
            X, y = loader.load_and_preprocess()
            available_datasets.append(dataset_id)
            print(f"   ✅ Dataset {dataset_id}: {X.shape[0]} samples")
        except Exception as e:
            print(f"   ❌ Dataset {dataset_id}: {e}")

    if not available_datasets:
        print("❌ No datasets available!")
        return None

    print(f"\n📊 Analysis will use {len(available_datasets)} datasets: {available_datasets}")
    print("\n🎯 Enhanced features:")
    print("   • Detailed CSV per classifier")
    print("   • Optuna parameters analysis")
    print("   • 6 PNG visualizations per classifier")
    print("   • Performance reports per classifier")
    print("   • Comprehensive classifier comparison")

    # Kullanıcı onayı
    confirm = input("\nBu gelişmiş ultimate analizi başlatmak istiyor musunuz? (y/n): ").lower()
    if not confirm.startswith('y'):
        print("❌ Analiz iptal edildi.")
        return None

    # Test modu seçimi
    test_mode = input("Test modunda çalıştırılsın mı? (y/n): ").lower().startswith('y')

    if test_mode:
        print("🧪 Test mode enabled")
        available_datasets = available_datasets[:3]
        balancer_ids = [1, 7, 8]
        models = ['svm', 'logistic']
        trials = 3
    else:
        print("🔬 Full mode enabled")
        available_datasets = available_datasets[:7]  # Limit for reasonable time
        balancer_ids = [0, 1, 2, 3, 4,5,6, 7, 8, 9]
        models = ['svm', 'logistic', 'knn']
        trials = 5

    # Enhanced analyzer kullan
    analyzer = EnhancedComprehensiveExperimentRunner(verbose=True, save_results=True)
    analyzer.multiple_trials_per_experiment = trials

    try:
        print(f"\n🔬 Starting enhanced comprehensive experiment...")
        print(f"   📊 Will generate 8 general PNG analyses")
        print(f"   🎯 Will generate {len(models)} * 6 = {len(models) * 6} classifier-specific PNG analyses")
        print(f"   📋 Will generate {len(models)} detailed reports")
        print(f"   🔄 Will generate comprehensive comparison analysis")

        # Ana analizi çalıştır
        results = analyzer.run_comprehensive_experiment(available_datasets, balancer_ids, models)

        print(f"\n🎉 ENHANCED ULTIMATE ANALYSIS WITH CLASSIFIER DETAILS COMPLETED!")
        print(f"📁 Results directory: {analyzer.result_manager.session_dir}")

        return analyzer

    except Exception as e:
        print(f"\n❌ Enhanced ultimate analysis failed: {e}")
        import traceback
        traceback.print_exc()
        return analyzer
# =================== HELPER FUNCTIONS FOR ULTIMATE ANALYSIS ===================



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

class EnhancedComprehensiveExperimentRunner(ComprehensiveExperimentRunner):
    """Enhanced experiment runner with detailed metrics and statistical testing"""

    def __init__(self, verbose=True, save_results=True):
        super().__init__(verbose, save_results)
        self.detailed_results = {}
        self.statistical_comparisons = {}
        self.multiple_trials_per_experiment = 5  # Her kombinasyon için 5 trial
        self.result_manager = EnhancedResultManager()

    def run_enhanced_single_experiment(self, dataset_id, balancer_id, models=['svm', 'logistic']):
        """Enhanced single experiment with multiple trials and detailed metrics"""

        dataset_name = DataLoaderFactory.get_available_datasets().get(dataset_id, f"Dataset_{dataset_id}")
        balancer_name = DataBalancerFactory.get_available_balancers().get(balancer_id, f"Balancer_{balancer_id}")

        if self.verbose:
            print(f"\n🔬 Running Enhanced: {dataset_name} + {balancer_name}")
            print("-" * 70)

        trial_results = []

        for trial in range(self.multiple_trials_per_experiment):
            try:
                if self.verbose:
                    print(f"  📊 Trial {trial + 1}/{self.multiple_trials_per_experiment}")

                config = MLPipelineConfig()
                config.DATASET_ID = dataset_id
                config.BALANCING_METHOD = balancer_id
                config.MODELS_TO_COMPARE = models
                config.VERBOSE = False
                config.SHOW_PLOTS = False
                config.TLBO_ITERATIONS = 30
                config.GAN_EPOCHS = 10
                config.RANDOM_STATE = 42 + trial

                runner = MLPipelineRunner(config)
                start_time = time.time()

                runner.step_1_load_data()
                runner.step_2_feature_selection()
                runner.step_3_data_balancing()
                runner.step_4_model_training()

                execution_time = time.time() - start_time

                # ✅✅✅ KRITIK: Bu metod MUTLAKA çağrılmalı
                if runner.model_comparison and runner.model_comparison.results:
                    trial_result = self._extract_detailed_metrics(runner, trial, execution_time)
                    trial_results.append(trial_result)

                    if self.verbose:
                        best_f1 = max([result['f1_score'] for result in trial_result['model_results'].values()])
                        print(f"    ✅ Trial {trial + 1}: Best F1 = {best_f1:.4f}")

            except Exception as e:
                if self.verbose:
                    print(f"    ❌ Trial {trial + 1} failed: {e}")
                import traceback
                traceback.print_exc()
                continue

        # Aggregate results
        if trial_results:
            aggregated_result = self._aggregate_trial_results(
                dataset_id, dataset_name, balancer_id, balancer_name, trial_results
            )

            # Store in experiment summary
            key = f"{dataset_name}_{balancer_name}"
            self.detailed_results[key] = aggregated_result
            self.experiment_summary.append(aggregated_result)

            if self.verbose:
                print(f"  🎯 Final Results:")
                print(f"    Accuracy:  {aggregated_result.get('accuracy_mean', 0):.4f}")
                print(f"    F1-Score:  {aggregated_result.get('f1_score_mean', 0):.4f}")

            return aggregated_result
        else:
            if self.verbose:
                print(f"  ❌ All trials failed for {dataset_name} + {balancer_name}")
            return None

    def _extract_detailed_metrics(self, runner, trial, execution_time):
        """Extract detailed metrics from a single trial - WITH ALIGNED DATA STORAGE"""

        print(f"      🔍 Extracting metrics for trial {trial}...")

        result = {
            'trial': trial,
            'execution_time': execution_time,
            'original_shape': runner.X_original.shape if runner.X_original is not None else None,
            'balanced_shape': runner.X_balanced.shape if runner.X_balanced is not None else None,
            'original_distribution': np.bincount(
                runner.y_original.astype(int)).tolist() if runner.y_original is not None else None,
            'balanced_distribution': np.bincount(
                runner.y_balanced.astype(int)).tolist() if runner.y_balanced is not None else None,
            'model_results': {}
        }

        # ✅ CRITICAL FIX: Store SELECTED data (after feature selection) instead of ORIGINAL
        # This ensures feature dimensions match between "original" and "balanced" for comparison

        if runner.X_selected is not None and runner.y_selected is not None:
            minority_class = np.argmin(np.bincount(runner.y_selected.astype(int)))
            minority_indices = np.where(runner.y_selected == minority_class)[0]

            result['original_minority_data'] = runner.X_selected[minority_indices].copy()
            result['original_minority_labels'] = runner.y_selected[minority_indices].copy()

            print(f"        ✓ Original MINORITY data: {result['original_minority_data'].shape}")
        else:
            result['original_minority_data'] = None
            result['original_minority_labels'] = None

            # 2. Synthetic minority data (GAN tarafından üretilen)
        if runner.X_balanced is not None and runner.y_balanced is not None:
            minority_class = np.argmin(np.bincount(runner.y_selected.astype(int)))

            # Balanced data'dan sadece synthetic olanları al
            original_minority_count = len(minority_indices)
            total_minority_count = np.sum(runner.y_balanced == minority_class)
            synthetic_count = total_minority_count - original_minority_count

            if synthetic_count > 0:
                # Balanced data'daki tüm minority samples
                balanced_minority_indices = np.where(runner.y_balanced == minority_class)[0]

                # Son synthetic_count kadarı synthetic'tir (GAN append ediyor)
                synthetic_indices = balanced_minority_indices[-synthetic_count:]

                result['synthetic_minority_data'] = runner.X_balanced[synthetic_indices].copy()
                result['synthetic_minority_labels'] = runner.y_balanced[synthetic_indices].copy()

                print(f"        ✓ Synthetic MINORITY data: {result['synthetic_minority_data'].shape}")
            else:
                result['synthetic_minority_data'] = None
                result['synthetic_minority_labels'] = None
        else:
            result['synthetic_minority_data'] = None
            result['synthetic_minority_labels'] = None

            # Feature names (selected features için)
        result['feature_names'] = None
        if hasattr(runner.feature_selector,
                   'selected_features_') and runner.feature_selector.selected_features_ is not None:
            if hasattr(runner, 'data_loader') and hasattr(runner.data_loader, 'feature_names'):
                all_feature_names = runner.data_loader.feature_names
                selected_indices = runner.feature_selector.selected_features_
                result['feature_names'] = [all_feature_names[i] for i in selected_indices]
            else:
                n_selected = len(runner.feature_selector.selected_features_)
                result['feature_names'] = [f'Selected_Feature_{i}' for i in range(n_selected)]
        elif result['original_minority_data'] is not None:
            n_features = result['original_minority_data'].shape[1]
            result['feature_names'] = [f'Feature_{i}' for i in range(n_features)]

        # System metrics (unchanged)
        system_info = SystemMonitor.get_system_info()
        result['system_metrics'] = {
            'memory_usage_mb': system_info.get('memory_usage_mb', 0),
            'cpu_usage_percent': system_info.get('cpu_usage_percent', 0),
            'available_memory_gb': system_info.get('available_memory_gb', 0)
        }

        # Extract metrics for each model (unchanged)
        for model_type, data in runner.model_comparison.results.items():
            model_trainer = data['trainer']
            model_results = data['results']

            y_test = model_trainer.y_test
            y_pred = model_trainer.best_model.predict(model_trainer.X_test)

            metrics = {
                'accuracy': model_results['accuracy'],
                'precision': model_results['precision'],
                'recall': model_results['recall'],
                'f1_score': model_results['f1_score'],
                'training_time': model_results['training_time']
            }

            # Add AUC for binary classification
            if len(np.unique(y_test)) == 2:
                try:
                    if hasattr(model_trainer.best_model, 'predict_proba'):
                        y_pred_proba = model_trainer.best_model.predict_proba(model_trainer.X_test)[:, 1]
                        from sklearn.metrics import roc_auc_score
                        metrics['auc'] = roc_auc_score(y_test, y_pred_proba)
                    else:
                        y_scores = model_trainer.best_model.decision_function(model_trainer.X_test)
                        metrics['auc'] = roc_auc_score(y_test, y_scores)
                except:
                    metrics['auc'] = np.nan

            # Additional metrics
            try:
                from sklearn.metrics import balanced_accuracy_score, matthews_corrcoef
                metrics['balanced_accuracy'] = balanced_accuracy_score(y_test, y_pred)
                metrics['matthews_corrcoef'] = matthews_corrcoef(y_test, y_pred)
            except:
                metrics['balanced_accuracy'] = np.nan
                metrics['matthews_corrcoef'] = np.nan

            result['model_results'][model_type] = metrics

        return result

    def _aggregate_trial_results(self, dataset_id, dataset_name, balancer_id, balancer_name, trial_results):
        """Aggregate results from multiple trials - ENSURE DATA PRESERVATION"""

        print(f"    🔄 Aggregating {len(trial_results)} trial results.")

        aggregated = {
            'dataset_id': dataset_id,
            'dataset_name': dataset_name,
            'balancer_id': balancer_id,
            'balancer_name': balancer_name,
            'num_trials': len(trial_results),
            'trial_results': trial_results
        }

        # ✅ KRITIK: İlk trial'dan data'yı al
        if trial_results and len(trial_results) > 0:
            first_trial = trial_results[0]

            # Data'yı kopyala
            aggregated['original_data'] = first_trial.get('original_data')
            aggregated['balanced_data'] = first_trial.get('balanced_data')
            aggregated['original_labels'] = first_trial.get('original_labels')
            aggregated['balanced_labels'] = first_trial.get('balanced_labels')
            aggregated['feature_names'] = first_trial.get('feature_names')

            # ✅✅✅ KRITIK FIX: minority/synthetic verileri de taşı
            aggregated['original_minority_data'] = first_trial.get('original_minority_data')
            aggregated['original_minority_labels'] = first_trial.get('original_minority_labels')
            aggregated['synthetic_minority_data'] = first_trial.get('synthetic_minority_data')
            aggregated['synthetic_minority_labels'] = first_trial.get('synthetic_minority_labels')

            # Debug output
            has_orig = aggregated['original_data'] is not None
            has_bal = aggregated['balanced_data'] is not None
            has_omin = aggregated['original_minority_data'] is not None
            has_smin = aggregated['synthetic_minority_data'] is not None

            print(f"      Aggregated data check: original={has_orig}, balanced={has_bal}, "
                  f"orig_minority={has_omin}, synth_minority={has_smin}")

            if has_orig:
                try:
                    print(f"        Original shape: {aggregated['original_data'].shape}")
                except:
                    pass
            if has_bal:
                try:
                    print(f"        Balanced shape: {aggregated['balanced_data'].shape}")
                except:
                    pass
            if has_omin:
                try:
                    print(f"        Original minority shape: {aggregated['original_minority_data'].shape}")
                except:
                    pass
            if has_smin:
                try:
                    print(f"        Synthetic minority shape: {aggregated['synthetic_minority_data'].shape}")
                except:
                    pass

        # Aggregate execution times
        execution_times = [tr['execution_time'] for tr in trial_results]
        aggregated['execution_time_mean'] = np.mean(execution_times)
        aggregated['execution_time_std'] = np.std(execution_times)
        aggregated['execution_time_min'] = np.min(execution_times)
        aggregated['execution_time_max'] = np.max(execution_times)

        # System metrics aggregation
        if trial_results and 'system_metrics' in trial_results[0]:
            system_metrics = {}
            for metric_name in ['memory_usage_mb', 'cpu_usage_percent', 'available_memory_gb']:
                values = []
                for tr in trial_results:
                    if 'system_metrics' in tr and metric_name in tr['system_metrics']:
                        values.append(tr['system_metrics'][metric_name])

                if values:
                    system_metrics[f'{metric_name}_mean'] = np.mean(values)
                    system_metrics[f'{metric_name}_std'] = np.std(values)

            aggregated['system_metrics_aggregated'] = system_metrics

        # Aggregate model results
        all_models = set()
        for trial_result in trial_results:
            all_models.update(trial_result['model_results'].keys())

        aggregated['all_model_results'] = {}

        for model_type in all_models:
            model_metrics = []
            for trial_result in trial_results:
                if model_type in trial_result['model_results']:
                    model_metrics.append(trial_result['model_results'][model_type])

            if model_metrics:
                aggregated_model = {}

                metrics_to_aggregate = [
                    'accuracy', 'precision', 'recall', 'f1_score', 'auc',
                    'balanced_accuracy', 'matthews_corrcoef', 'training_time'
                ]

                for metric in metrics_to_aggregate:
                    values = []
                    for mm in model_metrics:
                        if metric in mm and not (isinstance(mm[metric], (int, float)) and np.isnan(mm[metric])):
                            values.append(mm[metric])

                    if values:
                        aggregated_model[f'{metric}_mean'] = np.mean(values)
                        aggregated_model[f'{metric}_std'] = np.std(values)
                        aggregated_model[f'{metric}_values'] = values
                        aggregated_model[f'{metric}_median'] = np.median(values)
                        aggregated_model[f'{metric}_min'] = np.min(values)
                        aggregated_model[f'{metric}_max'] = np.max(values)
                        aggregated_model[f'{metric}_count'] = len(values)
                    else:
                        aggregated_model[f'{metric}_mean'] = np.nan
                        aggregated_model[f'{metric}_std'] = np.nan

                aggregated['all_model_results'][model_type] = aggregated_model

        # Find best model
        best_model_type = None
        best_f1_score = -1

        for model_type, model_data in aggregated['all_model_results'].items():
            f1_mean = model_data.get('f1_score_mean', 0)
            if not np.isnan(f1_mean) and f1_mean > best_f1_score:
                best_f1_score = f1_mean
                best_model_type = model_type

        aggregated['best_model'] = best_model_type

        # Legacy compatibility
        if best_model_type and best_model_type in aggregated['all_model_results']:
            best_model_data = aggregated['all_model_results'][best_model_type]

            legacy_metrics = ['accuracy', 'precision', 'recall', 'f1_score', 'auc',
                              'balanced_accuracy', 'matthews_corrcoef']
            for metric in legacy_metrics:
                if f'{metric}_mean' in best_model_data:
                    aggregated[f'{metric}_mean'] = best_model_data[f'{metric}_mean']
                    aggregated[f'{metric}_std'] = best_model_data[f'{metric}_std']

        # Balance improvement
        if trial_results and 'original_distribution' in trial_results[0] and 'balanced_distribution' in trial_results[
            0]:
            original_dist = trial_results[0]['original_distribution']
            balanced_dist = trial_results[0]['balanced_distribution']

            if len(original_dist) >= 2 and len(balanced_dist) >= 2:
                original_ratio = min(original_dist) / max(original_dist) if max(original_dist) > 0 else 0
                balanced_ratio = min(balanced_dist) / max(balanced_dist) if max(balanced_dist) > 0 else 0
                aggregated['balance_improvement'] = balanced_ratio - original_ratio
            else:
                aggregated['balance_improvement'] = 0

        return aggregated

    def generate_enhanced_comprehensive_report(self, total_execution_time):
        """Generate enhanced comprehensive experiment report - FIXED JSON & COLUMN ISSUES"""

        print("\n" + "=" * 100)
        print("📈 ENHANCED COMPREHENSIVE EXPERIMENT RESULTS")
        print("=" * 100)

        print(f"⏱️  Total Execution Time: {total_execution_time:.2f} seconds ({total_execution_time / 60:.1f} minutes)")
        print(f"✅ Successful Experiments: {len(self.experiment_summary)}")
        print(f"🔬 Statistical Comparisons: {len(self.statistical_comparisons)} datasets")
        print(f"📊 Trials per experiment: {self.multiple_trials_per_experiment}")

        if not self.experiment_summary:
            print("❌ No successful experiments to analyze!")
            return

        # Create comprehensive DataFrames with safe column handling
        summary_data = []
        detailed_model_data = []

        for result in self.experiment_summary:
            # Main summary row
            row = {
                'Dataset': result['dataset_name'],
                'Balancer': result['balancer_name'],
                'Best_Model': result['best_model'],
                'Num_Trials': result['num_trials'],
                'Execution_Time_Mean': result['execution_time_mean'],
                'Execution_Time_Std': result['execution_time_std'],
                'Execution_Time_Min': result.get('execution_time_min', 0),
                'Execution_Time_Max': result.get('execution_time_max', 0),
            }

            # FIXED: Safe system metrics handling
            if 'system_metrics_aggregated' in result:
                sys_metrics = result['system_metrics_aggregated']
                # Map system metrics to consistent column names
                sys_mapping = {
                    'memory_usage_mb_mean': 'Memory_MB',
                    'cpu_usage_percent_mean': 'CPU_Percent',
                    'memory_delta_mb_mean': 'Memory_Delta_MB',
                    'disk_usage_gb_mean': 'Disk_Usage_GB',
                    'available_memory_gb_mean': 'Available_Memory_GB'
                }

                for sys_key, col_name in sys_mapping.items():
                    if sys_key in sys_metrics:
                        row[col_name] = sys_metrics[sys_key]

            # Add best model metrics (with safe access)
            metric_names = ['accuracy', 'precision', 'recall', 'f1_score', 'auc', 'balanced_accuracy',
                            'matthews_corrcoef']
            for metric in metric_names:
                if f'{metric}_mean' in result:
                    row[f'Best_{metric}_mean'] = result[f'{metric}_mean']
                    row[f'Best_{metric}_std'] = result[f'{metric}_std']

            # Add balance information
            if 'balance_improvement' in result:
                row['Original_Balance_Ratio'] = result.get('original_balance_ratio', np.nan)
                row['Balanced_Balance_Ratio'] = result.get('balanced_balance_ratio', np.nan)
                row['Balance_Improvement'] = result.get('balance_improvement', np.nan)
                row['Final_Balance_Ratio'] = result.get('final_balance_ratio', np.nan)

            summary_data.append(row)

            # Detailed model data with safe access
            if 'all_model_results' in result:
                for model_name, model_data in result['all_model_results'].items():
                    model_row = {
                        'Dataset': result['dataset_name'],
                        'Balancer': result['balancer_name'],
                        'Model': model_name,
                        'Num_Trials': result['num_trials'],
                        'Is_Best_Model': (model_name == result['best_model']),
                    }

                    # Add all model metrics with safe access
                    all_possible_metrics = [
                        'accuracy', 'precision', 'recall', 'f1_score', 'auc', 'balanced_accuracy',
                        'matthews_corrcoef', 'specificity', 'sensitivity', 'macro_f1', 'weighted_f1',
                        'precision_positive', 'precision_negative', 'npv', 'fpr', 'fnr'
                    ]

                    for metric in all_possible_metrics:
                        if f'{metric}_mean' in model_data:
                            model_row[f'{metric}_mean'] = model_data[f'{metric}_mean']
                        if f'{metric}_std' in model_data:
                            model_row[f'{metric}_std'] = model_data[f'{metric}_std']

                    # Add model-specific metrics
                    model_specific = ['training_time', 'n_features_used', 'model_size_mb']
                    for ms_metric in model_specific:
                        if f'{ms_metric}_mean' in model_data:
                            model_row[f'{ms_metric}_mean'] = model_data[f'{ms_metric}_mean']

                    detailed_model_data.append(model_row)

        df_summary = pd.DataFrame(summary_data)
        df_detailed = pd.DataFrame(detailed_model_data)

        # Display enhanced summary statistics
        print("\n📊 ENHANCED SUMMARY STATISTICS:")
        print("-" * 70)

        # Best performing combinations for each metric (safe access)
        metrics_to_report = []
        for metric in ['Best_accuracy_mean', 'Best_precision_mean', 'Best_recall_mean', 'Best_f1_score_mean',
                       'Best_auc_mean']:
            if metric in df_summary.columns:
                metrics_to_report.append(metric)

        print(f"\n🏆 TOP 5 PERFORMERS PER METRIC:")
        for metric in metrics_to_report:
            print(f"\n  📈 {metric.replace('Best_', '').replace('_mean', '').upper()}:")
            top_5 = df_summary.nlargest(5, metric)[['Dataset', 'Balancer', metric]].round(4)
            for idx, (_, row) in enumerate(top_5.iterrows(), 1):
                print(f"    {idx}. {row['Dataset']} + {row['Balancer']}: {row[metric]:.4f}")

        # Model-specific performance analysis (with safe access)
        if not df_detailed.empty and 'f1_score_mean' in df_detailed.columns:
            print(f"\n🤖 MODEL-SPECIFIC PERFORMANCE ANALYSIS:")
            print("-" * 50)

            simple_model_perf = df_detailed.groupby('Model').agg({
                'f1_score_mean': ['mean', 'std', 'count']
            }).round(4)
            simple_model_perf.columns = ['F1_Mean', 'F1_Std', 'F1_Count']
            simple_model_perf = simple_model_perf.sort_values('F1_Mean', ascending=False)

            print("Overall Model Ranking (by F1-Score):")
            print(simple_model_perf)

            # Model win rate analysis
            print(f"\n🏆 MODEL WIN RATES:")
            best_models = df_summary['Best_Model'].value_counts()
            total_experiments = len(df_summary)

            for model, wins in best_models.items():
                win_rate = (wins / total_experiments) * 100
                print(f"   {model}: {wins}/{total_experiments} wins ({win_rate:.1f}%)")

        # System resource analysis with safe column access
        if 'Memory_MB' in df_summary.columns:
            print(f"\n💻 SYSTEM RESOURCE ANALYSIS:")
            print("-" * 50)

            resource_columns = {
                'Memory_MB': 'Memory (MB)',
                'CPU_Percent': 'CPU (%)',
                'Memory_Delta_MB': 'Memory Delta (MB)',
                'Execution_Time_Mean': 'Time (s)'
            }

            # Only use columns that actually exist
            available_resource_cols = {k: v for k, v in resource_columns.items() if k in df_summary.columns}

            if available_resource_cols:
                resource_stats = df_summary.groupby('Balancer')[list(available_resource_cols.keys())].mean().round(2)

                print("Resource Usage by Balancer:")
                header = "Balancer | " + " | ".join([f"{v}" for v in available_resource_cols.values()])
                print(header)
                print("-" * len(header))

                for balancer in resource_stats.index:
                    values = []
                    for col in available_resource_cols.keys():
                        values.append(f"{resource_stats.loc[balancer, col]:>7.1f}")

                    row = f"{balancer:<12} | " + " | ".join(values)
                    print(row)
        print("\n🔍 Creating feature distribution and correlation analysis...")
        try:
            self.result_manager.create_feature_distribution_analysis(self)
            print("  ✅ Feature analysis completed")
        except Exception as e:
            print(f"  ⚠️ Feature analysis failed: {e}")
        # Statistical significance summary
        if self.statistical_comparisons:
            print(f"\n🔬 STATISTICAL SIGNIFICANCE SUMMARY:")
            print("-" * 50)

            total_comparisons = 0
            significant_comparisons = 0
            practically_significant_comparisons = 0

            for dataset_name, comparisons in self.statistical_comparisons.items():
                print(f"\n📊 {dataset_name}:")

                dataset_sig_count = 0
                for comparison_name, results in comparisons.items():
                    balancer1, balancer2 = comparison_name.split('_vs_')

                    for metric, test_result in results.items():
                        if isinstance(test_result, dict) and 'p_value' in test_result:
                            total_comparisons += 1

                            if test_result['significant']:
                                significant_comparisons += 1
                                dataset_sig_count += 1
                                winner = test_result['winner']
                                p_val = test_result['p_value']
                                effect = test_result['effect_size']

                                significance_marker = "⭐" if test_result['practically_significant'] else "✓"
                                if test_result['practically_significant']:
                                    practically_significant_comparisons += 1

                                print(
                                    f"  {significance_marker} {metric}: {winner} beats {balancer1 if winner == balancer2 else balancer2}")
                                print(f"    (p={p_val:.4f}, effect={effect:.3f})")

                if dataset_sig_count == 0:
                    print("  No significant differences found")

            if total_comparisons > 0:
                print(f"\n📈 STATISTICAL SUMMARY:")
                print(f"   Total comparisons: {total_comparisons}")
                print(
                    f"   Statistically significant: {significant_comparisons} ({significant_comparisons / total_comparisons * 100:.1f}%)")
                print(
                    f"   Practically significant: {practically_significant_comparisons} ({practically_significant_comparisons / total_comparisons * 100:.1f}%)")

        # Generate enhanced visualizations (with error handling)
        try:
            self.create_enhanced_experiment_visualizations(df_summary)
        except Exception as e:
            print(f"\n⚠️ Visualization error: {e}")
            print("Continuing with result saving...")

        # FIXED: Save comprehensive results with proper JSON handling
        if self.save_results:
            timestamp = time.strftime("%Y%m%d_%H%M%S")

            try:
                # Save main summary
                summary_filename = f"enhanced_ml_pipeline_summary_{timestamp}.csv"
                df_summary.to_csv(summary_filename, index=False)

                # Save detailed model results
                detailed_filename = f"enhanced_ml_pipeline_detailed_{timestamp}.csv"
                df_detailed.to_csv(detailed_filename, index=False)

                print(f"\n💾 Enhanced results saved:")
                print(f"   📊 Summary results: {summary_filename}")
                print(f"   🤖 Detailed model results: {detailed_filename}")

                # FIXED: Save statistical comparisons with proper JSON serialization
                try:
                    stats_filename = f"statistical_comparisons_{timestamp}.json"
                    self._save_statistical_comparisons_safe(stats_filename)
                    print(f"   📈 Statistical comparisons: {stats_filename}")
                except Exception as e:
                    print(f"   ⚠️ Could not save statistical comparisons: {e}")

                # Generate executive summary
                try:
                    exec_summary_filename = f"executive_summary_{timestamp}.txt"
                    self._generate_executive_summary(df_summary, df_detailed, exec_summary_filename)
                    print(f"   📋 Executive summary: {exec_summary_filename}")
                except Exception as e:
                    print(f"   ⚠️ Could not generate executive summary: {e}")

            except Exception as e:
                print(f"\n❌ Error saving results: {e}")

    def _save_statistical_comparisons_safe(self, filename):
        """Safely save statistical comparisons with proper JSON serialization"""
        import json

        def make_json_serializable(obj):
            """Convert objects to JSON-serializable format"""
            if isinstance(obj, (np.integer, np.int64, np.int32)):
                return int(obj)
            elif isinstance(obj, (np.floating, np.float64, np.float32)):
                return float(obj)
            elif isinstance(obj, np.ndarray):
                return obj.tolist()
            elif isinstance(obj, (np.bool_, bool)):
                return bool(obj)
            elif isinstance(obj, dict):
                return {k: make_json_serializable(v) for k, v in obj.items()}
            elif isinstance(obj, list):
                return [make_json_serializable(item) for item in obj]
            else:
                return str(obj)  # Convert any other type to string

        try:
            # Convert all statistical comparisons to JSON-safe format
            json_safe_comparisons = make_json_serializable(self.statistical_comparisons)

            with open(filename, 'w') as f:
                json.dump(json_safe_comparisons, f, indent=2)

        except Exception as e:
            # Fallback: save as simplified text format
            fallback_filename = filename.replace('.json', '_fallback.txt')
            with open(fallback_filename, 'w') as f:
                f.write("STATISTICAL COMPARISONS SUMMARY\n")
                f.write("=" * 40 + "\n\n")

                for dataset, comparisons in self.statistical_comparisons.items():
                    f.write(f"Dataset: {dataset}\n")
                    f.write("-" * 20 + "\n")

                    for comp_name, comp_results in comparisons.items():
                        f.write(f"Comparison: {comp_name}\n")

                        for metric, result in comp_results.items():
                            if isinstance(result, dict):
                                f.write(f"  {metric}:\n")
                                for k, v in result.items():
                                    f.write(f"    {k}: {v}\n")
                            else:
                                f.write(f"  {metric}: {result}\n")
                        f.write("\n")
                    f.write("\n")

                f.write(f"Generated: {time.strftime('%Y-%m-%d %H:%M:%S')}\n")

            print(f"   📊 Fallback statistical summary: {fallback_filename}")
            raise Exception(f"JSON save failed, created fallback: {e}")

    def _generate_executive_summary(self, df_summary, df_detailed, filename):
        """Generate executive summary report - with error handling"""

        try:
            with open(filename, 'w') as f:
                f.write("ENHANCED ML PIPELINE EXPERIMENT - EXECUTIVE SUMMARY\n")
                f.write("=" * 60 + "\n\n")

                # Overview
                f.write("OVERVIEW:\n")
                f.write(f"• Total experiments: {len(df_summary)}\n")
                f.write(f"• Datasets tested: {df_summary['Dataset'].nunique()}\n")
                f.write(f"• Balancers tested: {df_summary['Balancer'].nunique()}\n")
                f.write(
                    f"• Models tested: {df_detailed['Model'].nunique() if not df_detailed.empty and 'Model' in df_detailed.columns else 'N/A'}\n")
                f.write(f"• Average trials per experiment: {df_summary['Num_Trials'].mean():.1f}\n\n")

                # Key findings
                f.write("KEY FINDINGS:\n")

                # Best overall combination (safe access)
                f1_col = next((col for col in df_summary.columns if 'f1_score_mean' in col), None)
                if f1_col:
                    best_combo = df_summary.loc[df_summary[f1_col].idxmax()]
                    f.write(f"• Best combination: {best_combo['Dataset']} + {best_combo['Balancer']}\n")
                    f.write(f"  F1-Score: {best_combo[f1_col]:.4f}\n")
                    f.write(f"  Best model: {best_combo['Best_Model']}\n\n")

                f.write(f"\nGenerated: {time.strftime('%Y-%m-%d %H:%M:%S')}\n")
        except Exception as e:
            print(f"Error generating executive summary: {e}")
            # Create a minimal summary file
            with open(filename, 'w') as f:
                f.write("ENHANCED ML PIPELINE EXPERIMENT - EXECUTIVE SUMMARY\n")
                f.write("=" * 60 + "\n\n")
                f.write(f"Total experiments: {len(df_summary)}\n")
                f.write(f"Generated: {time.strftime('%Y-%m-%d %H:%M:%S')}\n")
                f.write(f"\nNote: Detailed summary generation failed: {e}\n")
    def _perform_statistical_comparisons(self):
        """Perform statistical comparisons between balancers"""

        print("\n🔬 PERFORMING STATISTICAL COMPARISONS...")
        print("-" * 60)

        from scipy.stats import mannwhitneyu, wilcoxon
        from scipy import stats

        # Group results by dataset for comparison
        dataset_groups = {}
        for result in self.experiment_summary:
            dataset = result['dataset_name']
            if dataset not in dataset_groups:
                dataset_groups[dataset] = {}
            dataset_groups[dataset][result['balancer_name']] = result

        # Perform pairwise comparisons for each dataset
        for dataset_name, balancer_results in dataset_groups.items():
            if len(balancer_results) < 2:
                continue

            print(f"\n📊 Statistical comparisons for {dataset_name}:")

            dataset_comparisons = {}
            balancer_names = list(balancer_results.keys())

            # Pairwise comparisons
            for i, balancer1 in enumerate(balancer_names):
                for j, balancer2 in enumerate(balancer_names[i + 1:], i + 1):

                    result1 = balancer_results[balancer1]
                    result2 = balancer_results[balancer2]

                    comparison_key = f"{balancer1}_vs_{balancer2}"
                    comparison_result = {}

                    # Compare different metrics
                    metrics_to_compare = ['accuracy', 'precision', 'recall', 'f1_score']
                    if not np.isnan(result1.get('auc_mean', np.nan)):
                        metrics_to_compare.append('auc')

                    for metric in metrics_to_compare:
                        values1 = result1.get(f'{metric}_values', [])
                        values2 = result2.get(f'{metric}_values', [])

                        if len(values1) >= 3 and len(values2) >= 3:
                            try:
                                # Mann-Whitney U test
                                statistic, p_value = mannwhitneyu(values1, values2, alternative='two-sided')

                                # Effect size (Cohen's d)
                                pooled_std = np.sqrt((np.var(values1) + np.var(values2)) / 2)
                                if pooled_std > 0:
                                    effect_size = abs(np.mean(values1) - np.mean(values2)) / pooled_std
                                else:
                                    effect_size = 0

                                # Determine significance and practical significance
                                significant = p_value < 0.05
                                practically_significant = effect_size > 0.5  # Medium effect size

                                comparison_result[metric] = {
                                    'statistic': statistic,
                                    'p_value': p_value,
                                    'effect_size': effect_size,
                                    'significant': significant,
                                    'practically_significant': practically_significant,
                                    'winner': balancer1 if np.mean(values1) > np.mean(values2) else balancer2,
                                    'mean_diff': np.mean(values1) - np.mean(values2),
                                    'mean1': np.mean(values1),
                                    'mean2': np.mean(values2)
                                }

                                if significant and self.verbose:
                                    winner = comparison_result[metric]['winner']
                                    print(f"  🔍 {metric}: {balancer1} vs {balancer2}")
                                    print(f"    Winner: {winner} (p={p_value:.4f}, effect={effect_size:.3f})")

                            except Exception as e:
                                if self.verbose:
                                    print(f"  ⚠️ Statistical test failed for {metric}: {e}")
                                comparison_result[metric] = {'error': str(e)}

                    dataset_comparisons[comparison_key] = comparison_result

            self.statistical_comparisons[dataset_name] = dataset_comparisons

    def run_comprehensive_experiment(self, dataset_ids=None, balancer_ids=None, models=['svm', 'logistic']):
        """Enhanced comprehensive experiment with detailed metrics"""

        print("\n" + "=" * 100)
        print("🧪 ENHANCED COMPREHENSIVE ML PIPELINE EXPERIMENT")
        print("=" * 100)

        # Default to all available datasets and balancers
        if dataset_ids is None:
            dataset_ids = [1, 2, 3, 4, 5, 6, 7]  # All real datasets

        if balancer_ids is None:
            balancer_ids = [0, 1, 2, 3, 4, 5,6,7, 8, 9]  # All balancers except complex GAN methods

        print(f"📊 Enhanced Experiment Plan:")
        print(f"   Datasets: {len(dataset_ids)} ({dataset_ids})")
        print(f"   Balancers: {len(balancer_ids)} ({balancer_ids})")
        print(f"   Models: {models}")
        print(f"   Trials per combination: {self.multiple_trials_per_experiment}")
        print(f"   Total Experiments: {len(dataset_ids) * len(balancer_ids) * self.multiple_trials_per_experiment}")
        print(f"   Metrics: Accuracy, Precision, Recall, F1-Score, AUC, Balanced Accuracy, MCC")

        experiment_count = 0
        total_experiments = len(dataset_ids) * len(balancer_ids)
        overall_start_time = time.time()

        # Run enhanced experiments
        for dataset_id in dataset_ids:
            for balancer_id in balancer_ids:
                experiment_count += 1

                print(f"\n📈 Progress: {experiment_count}/{total_experiments}")

                self.run_enhanced_single_experiment(dataset_id, balancer_id, models)

        total_time = time.time() - overall_start_time

        # Perform statistical comparisons
        self._perform_statistical_comparisons()

        # Generate enhanced comprehensive report
        self.generate_enhanced_comprehensive_report(total_time)

        if self.save_results and hasattr(self, 'result_manager'):
            self.result_manager.create_separate_png_analyses(self)
        self.result_manager.generate_general_evaluation(self)
        return self.detailed_results

    def create_enhanced_experiment_visualizations(self, df):
        """Create enhanced comprehensive visualizations with statistical insights - SAFE VERSION"""
        try:
            fig = plt.figure(figsize=(20, 15))

            # Check available columns first
            available_cols = df.columns.tolist()

            # 1. Multi-metric performance heatmap (if available)
            ax1 = plt.subplot(3, 4, 1)

            # Find available metric columns
            metric_cols = []
            for metric in ['Best_accuracy_mean', 'Best_precision_mean', 'Best_recall_mean', 'Best_f1_score_mean',
                           'Best_auc_mean']:
                if metric in available_cols:
                    metric_cols.append(metric)

            if metric_cols and 'Balancer' in available_cols:
                heatmap_data = df.groupby('Balancer')[metric_cols].mean()
                if not heatmap_data.empty:
                    sns.heatmap(heatmap_data.T, annot=True, fmt='.3f', cmap='RdYlGn', ax=ax1)
                    ax1.set_title('Multi-Metric Performance Heatmap', fontweight='bold')
                else:
                    ax1.text(0.5, 0.5, 'No metric data available', ha='center', va='center', transform=ax1.transAxes)
            else:
                ax1.text(0.5, 0.5, 'Insufficient data\nfor heatmap', ha='center', va='center', transform=ax1.transAxes)
                ax1.set_title('Performance Heatmap', fontweight='bold')

            # 2. F1-Score comparison (if available)
            ax2 = plt.subplot(3, 4, 2)
            f1_col = next((col for col in available_cols if 'f1_score_mean' in col), None)

            if f1_col and 'Balancer' in available_cols:
                try:
                    f1_data = df.groupby('Balancer')[f1_col].mean().sort_values(ascending=False)
                    if not f1_data.empty:
                        f1_data.plot(kind='bar', ax=ax2, color='skyblue', alpha=0.8)
                        ax2.set_title('F1-Score Comparison')
                        ax2.set_ylabel('F1-Score')
                        ax2.tick_params(axis='x', rotation=45)
                    else:
                        ax2.text(0.5, 0.5, 'No F1 data', ha='center', va='center', transform=ax2.transAxes)
                except Exception as e:
                    ax2.text(0.5, 0.5, f'F1 plot error:\n{str(e)[:20]}...', ha='center', va='center',
                             transform=ax2.transAxes)
            else:
                ax2.text(0.5, 0.5, 'F1-Score not\navailable', ha='center', va='center', transform=ax2.transAxes)
            ax2.set_title('F1-Score Comparison')

            # 3. Execution time comparison (if available)
            ax3 = plt.subplot(3, 4, 3)
            time_col = next((col for col in available_cols if 'Time_Mean' in col or 'Execution_Time_Mean' in col), None)

            if time_col and 'Balancer' in available_cols:
                try:
                    time_data = df.groupby('Balancer')[time_col].mean().sort_values()
                    if not time_data.empty:
                        time_data.plot(kind='bar', ax=ax3, color='orange', alpha=0.8)
                        ax3.set_title('Execution Time Comparison')
                        ax3.set_ylabel('Time (seconds)')
                        ax3.tick_params(axis='x', rotation=45)
                    else:
                        ax3.text(0.5, 0.5, 'No time data', ha='center', va='center', transform=ax3.transAxes)
                except Exception as e:
                    ax3.text(0.5, 0.5, f'Time plot error:\n{str(e)[:20]}...', ha='center', va='center',
                             transform=ax3.transAxes)
            else:
                ax3.text(0.5, 0.5, 'Execution time\nnot available', ha='center', va='center', transform=ax3.transAxes)
            ax3.set_title('Execution Time Comparison')

            # 4. Dataset difficulty (if available)
            ax4 = plt.subplot(3, 4, 4)
            if f1_col and 'Dataset' in available_cols:
                try:
                    dataset_difficulty = df.groupby('Dataset')[f1_col].mean().sort_values()
                    if not dataset_difficulty.empty:
                        dataset_difficulty.plot(kind='barh', ax=ax4, color='coral', alpha=0.8)
                        ax4.set_title('Dataset Difficulty\n(Lower F1 = Harder)')
                        ax4.set_xlabel('Average F1-Score')
                    else:
                        ax4.text(0.5, 0.5, 'No dataset data', ha='center', va='center', transform=ax4.transAxes)
                except Exception as e:
                    ax4.text(0.5, 0.5, f'Dataset plot error:\n{str(e)[:20]}...', ha='center', va='center',
                             transform=ax4.transAxes)
            else:
                ax4.text(0.5, 0.5, 'Dataset analysis\nnot available', ha='center', va='center', transform=ax4.transAxes)
            ax4.set_title('Dataset Difficulty Analysis')

            # 5. Performance vs Time scatter (if available)
            ax5 = plt.subplot(3, 4, 5)
            if time_col and f1_col:
                try:
                    balance_col = next((col for col in available_cols if 'Balance_Improvement' in col), None)

                    if balance_col:
                        scatter = ax5.scatter(df[time_col], df[f1_col],
                                              c=df[balance_col], cmap='coolwarm', alpha=0.7)
                        plt.colorbar(scatter, ax=ax5, label='Balance Improvement')
                    else:
                        ax5.scatter(df[time_col], df[f1_col], alpha=0.7, color='blue')

                    ax5.set_xlabel('Execution Time (seconds)')
                    ax5.set_ylabel('F1-Score')
                    ax5.set_title('Performance vs Time')
                except Exception as e:
                    ax5.text(0.5, 0.5, f'Scatter plot error:\n{str(e)[:20]}...', ha='center', va='center',
                             transform=ax5.transAxes)
            else:
                ax5.text(0.5, 0.5, 'Insufficient data\nfor scatter plot', ha='center', va='center',
                         transform=ax5.transAxes)
            ax5.set_title('Performance vs Time')

            # 6. Memory usage (if available)
            ax6 = plt.subplot(3, 4, 6)
            memory_cols = [col for col in available_cols if 'memory' in col.lower() and 'mean' in col.lower()]
            memory_col = memory_cols[0] if memory_cols else None

            if memory_col and 'Balancer' in available_cols:
                try:
                    memory_data = df.groupby('Balancer')[memory_col].mean().sort_values()
                    if not memory_data.empty:
                        memory_data.plot(kind='bar', ax=ax6, color='purple', alpha=0.8)
                        ax6.set_title('Memory Usage by Balancer')
                        ax6.set_ylabel('Memory (MB)')
                        ax6.tick_params(axis='x', rotation=45)
                    else:
                        ax6.text(0.5, 0.5, 'No memory data', ha='center', va='center', transform=ax6.transAxes)
                except Exception as e:
                    ax6.text(0.5, 0.5, f'Memory plot error:\n{str(e)[:20]}...', ha='center', va='center',
                             transform=ax6.transAxes)
            else:
                ax6.text(0.5, 0.5, 'Memory usage\nnot available', ha='center', va='center', transform=ax6.transAxes)
            ax6.set_title('Memory Usage Analysis')

            # 7. Model win rate (if available)
            ax7 = plt.subplot(3, 4, 7)
            if 'Best_Model' in available_cols:
                try:
                    model_wins = df['Best_Model'].value_counts()
                    if not model_wins.empty:
                        model_wins.plot(kind='pie', ax=ax7, autopct='%1.1f%%', startangle=90)
                        ax7.set_title('Model Win Rate')
                    else:
                        ax7.text(0.5, 0.5, 'No model data', ha='center', va='center', transform=ax7.transAxes)
                except Exception as e:
                    ax7.text(0.5, 0.5, f'Model pie error:\n{str(e)[:20]}...', ha='center', va='center',
                             transform=ax7.transAxes)
            else:
                ax7.text(0.5, 0.5, 'Model information\nnot available', ha='center', va='center',
                         transform=ax7.transAxes)
            ax7.set_title('Model Win Rate')

            # 8. Balance improvement (if available)
            ax8 = plt.subplot(3, 4, 8)
            balance_col = next((col for col in available_cols if 'Balance_Improvement' in col), None)

            if balance_col and 'Balancer' in available_cols:
                try:
                    balance_data = df.groupby('Balancer')[balance_col].mean().sort_values(ascending=False)
                    if not balance_data.empty:
                        balance_data.plot(kind='bar', ax=ax8, color='green', alpha=0.8)
                        ax8.set_title('Balance Improvement by Balancer')
                        ax8.set_ylabel('Balance Improvement')
                        ax8.tick_params(axis='x', rotation=45)
                    else:
                        ax8.text(0.5, 0.5, 'No balance data', ha='center', va='center', transform=ax8.transAxes)
                except Exception as e:
                    ax8.text(0.5, 0.5, f'Balance plot error:\n{str(e)[:20]}...', ha='center', va='center',
                             transform=ax8.transAxes)
            else:
                ax8.text(0.5, 0.5, 'Balance improvement\nnot available', ha='center', va='center',
                         transform=ax8.transAxes)
            ax8.set_title('Balance Improvement Analysis')

            # 9-12. Individual metrics (if available)
            individual_metrics = ['Best_accuracy_mean', 'Best_precision_mean', 'Best_recall_mean']
            available_individual = [m for m in individual_metrics if m in available_cols]

            for i, metric in enumerate(available_individual[:4]):  # Max 4 plots
                ax = plt.subplot(3, 4, 9 + i)
                try:
                    if 'Balancer' in available_cols:
                        metric_data = df.groupby('Balancer')[metric].mean().sort_values(ascending=False)
                        if not metric_data.empty:
                            metric_data.plot(kind='bar', ax=ax, alpha=0.7)
                            ax.set_title(f'{metric.replace("Best_", "").replace("_mean", "").title()} Comparison')
                            ax.tick_params(axis='x', rotation=45)
                        else:
                            ax.text(0.5, 0.5, f'No {metric} data', ha='center', va='center', transform=ax.transAxes)
                    else:
                        ax.text(0.5, 0.5, f'{metric}\nnot available', ha='center', va='center', transform=ax.transAxes)
                except Exception as e:
                    ax.text(0.5, 0.5, f'{metric}\nplot error', ha='center', va='center', transform=ax.transAxes)

                ax.set_title(f'{metric.replace("Best_", "").replace("_mean", "").title()} Analysis')

            # Fill remaining subplots with summary info
            remaining_plots = 4 - len(available_individual)
            if remaining_plots > 0:
                for i in range(remaining_plots):
                    ax = plt.subplot(3, 4, 9 + len(available_individual) + i)

                    if i == 0:  # Summary statistics
                        ax.axis('off')

                        # Create summary text
                        summary_text = []
                        summary_text.append(f"Total Experiments: {len(df)}")

                        if f1_col:
                            summary_text.append(f"Best F1-Score: {df[f1_col].max():.4f}")
                            summary_text.append(f"Avg F1-Score: {df[f1_col].mean():.4f}")

                        if 'Balancer' in available_cols:
                            summary_text.append(f"Balancers Tested: {df['Balancer'].nunique()}")

                        if 'Dataset' in available_cols:
                            summary_text.append(f"Datasets Tested: {df['Dataset'].nunique()}")

                        if time_col:
                            summary_text.append(f"Total Time: {df[time_col].sum() / 60:.0f} min")

                        # Display summary
                        summary_str = '\n'.join(summary_text)
                        ax.text(0.1, 0.9, summary_str, transform=ax.transAxes,
                                fontsize=12, verticalalignment='top',
                                bbox=dict(boxstyle='round', facecolor='lightblue', alpha=0.8))
                        ax.set_title('Experiment Summary', fontweight='bold')

                    else:  # Empty plots
                        ax.text(0.5, 0.5, 'Additional Analysis\nSlot Available',
                                ha='center', va='center', transform=ax.transAxes,
                                bbox=dict(boxstyle='round', facecolor='lightgray', alpha=0.5))
                        ax.set_title(f'Analysis Slot {i + 1}')
                        ax.axis('off')

            plt.suptitle('ENHANCED COMPREHENSIVE ANALYSIS RESULTS\nDetailed Performance Dashboard',
                         fontsize=14, fontweight='bold', y=0.98)

            plt.tight_layout()

            # Save visualization
            timestamp = time.strftime("%Y%m%d_%H%M%S")
            viz_filename = f'enhanced_experiment_visualization_{timestamp}.png'
            plt.savefig(viz_filename, dpi=300, bbox_inches='tight', facecolor='white')

            print(f"\n📈 Visualization saved: {viz_filename}")
            plt.show()

        except Exception as e:
            print(f"❌ Visualization creation failed: {e}")
            if self.verbose:
                import traceback
                traceback.print_exc()

            # Create a simple fallback visualization
            try:
                self._create_fallback_visualization(df)
            except Exception as fallback_error:
                print(f"❌ Fallback visualization also failed: {fallback_error}")

    def _create_fallback_visualization(self, df):
        """Create a simple fallback visualization when main visualization fails"""
        try:
            fig, ax = plt.subplots(1, 1, figsize=(10, 6))

            # Try to create at least one simple plot
            if 'Balancer' in df.columns:
                # Count experiments per balancer
                balancer_counts = df['Balancer'].value_counts()
                balancer_counts.plot(kind='bar', ax=ax, color='lightblue', alpha=0.8)
                ax.set_title('Experiments per Balancer', fontweight='bold')
                ax.set_ylabel('Number of Experiments')
                ax.tick_params(axis='x', rotation=45)
            else:
                # Just show a summary text
                ax.text(0.5, 0.5,
                        f'Experiment Summary\n\nTotal Experiments: {len(df)}\nColumns Available: {len(df.columns)}',
                        ha='center', va='center', transform=ax.transAxes,
                        bbox=dict(boxstyle='round', facecolor='lightgreen', alpha=0.8))
                ax.axis('off')
                ax.set_title('Basic Experiment Summary', fontweight='bold')

            plt.tight_layout()

            # Save fallback visualization
            timestamp = time.strftime("%Y%m%d_%H%M%S")
            fallback_filename = f'fallback_visualization_{timestamp}.png'
            plt.savefig(fallback_filename, dpi=300, bbox_inches='tight')

            print(f"📊 Fallback visualization saved: {fallback_filename}")
            plt.show()

        except Exception as e:
            print(f"❌ Even fallback visualization failed: {e}")

    def _plot_statistical_significance_heatmap(self, ax):
        """Plot statistical significance heatmap - SAFE VERSION"""
        try:
            if not self.statistical_comparisons:
                ax.text(0.5, 0.5, 'No Statistical\nComparisons Available',
                        ha='center', va='center', transform=ax.transAxes,
                        bbox=dict(boxstyle='round', facecolor='lightyellow', alpha=0.8))
                ax.set_title('Statistical Significance Matrix')
                ax.axis('off')
                return

            # Aggregate significance results across datasets
            all_comparisons = {}
            for dataset, comparisons in self.statistical_comparisons.items():
                for comp_name, comp_results in comparisons.items():
                    if comp_name not in all_comparisons:
                        all_comparisons[comp_name] = []

                    # Count significant results for this comparison
                    sig_count = 0
                    total_count = 0
                    for metric, result in comp_results.items():
                        if isinstance(result, dict) and 'significant' in result:
                            total_count += 1
                            if result['significant']:
                                sig_count += 1

                    if total_count > 0:
                        all_comparisons[comp_name].append(sig_count / total_count)

            # Create significance visualization
            comparison_names = list(all_comparisons.keys())
            if comparison_names and len(comparison_names) > 0:
                avg_significance = [np.mean(scores) if scores else 0 for scores in all_comparisons.values()]

                # Create horizontal bar chart
                y_pos = range(len(comparison_names))
                bars = ax.barh(y_pos, avg_significance, alpha=0.7, color='green')

                ax.set_yticks(y_pos)
                ax.set_yticklabels([name.replace('_vs_', ' vs ') for name in comparison_names], fontsize=8)
                ax.set_xlabel('Average Significance Rate')
                ax.set_title('Statistical Significance Rate\nAcross All Comparisons', fontweight='bold')
                ax.set_xlim(0, 1)

                # Add value labels
                for i, (bar, value) in enumerate(zip(bars, avg_significance)):
                    ax.text(value + 0.01, bar.get_y() + bar.get_height() / 2,
                            f'{value:.2f}', va='center', fontsize=8)

            else:
                ax.text(0.5, 0.5, 'No Valid\nComparisons Found',
                        ha='center', va='center', transform=ax.transAxes)
                ax.set_title('Statistical Significance Matrix')
                ax.axis('off')

        except Exception as e:
            ax.text(0.5, 0.5, f'Significance Plot\nError: {str(e)[:30]}...',
                    ha='center', va='center', transform=ax.transAxes,
                    bbox=dict(boxstyle='round', facecolor='lightcoral', alpha=0.8))
            ax.set_title('Statistical Significance Matrix')
            ax.axis('off')

    def _plot_statistical_significance_heatmap(self, ax):
        """Plot statistical significance heatmap"""
        try:
            if not self.statistical_comparisons:
                ax.text(0.5, 0.5, 'No Statistical\nComparisons Available',
                        ha='center', va='center', transform=ax.transAxes)
                ax.set_title('Statistical Significance Matrix')
                return

            # Aggregate significance results across datasets
            all_comparisons = {}
            for dataset, comparisons in self.statistical_comparisons.items():
                for comp_name, comp_results in comparisons.items():
                    if comp_name not in all_comparisons:
                        all_comparisons[comp_name] = []

                    # Count significant results for this comparison
                    sig_count = 0
                    total_count = 0
                    for metric, result in comp_results.items():
                        if isinstance(result, dict) and 'significant' in result:
                            total_count += 1
                            if result['significant']:
                                sig_count += 1

                    if total_count > 0:
                        all_comparisons[comp_name].append(sig_count / total_count)

            # Create significance matrix
            comparison_names = list(all_comparisons.keys())
            if comparison_names:
                avg_significance = [np.mean(scores) for scores in all_comparisons.values()]

                # Simple bar chart for significance
                ax.barh(range(len(comparison_names)), avg_significance, alpha=0.7)
                ax.set_yticks(range(len(comparison_names)))
                ax.set_yticklabels([name.replace('_vs_', '\nvs\n') for name in comparison_names], fontsize=8)
                ax.set_xlabel('Avg Significance Rate')
                ax.set_title('Statistical Significance Rate\nAcross All Comparisons')

        except Exception as e:
            ax.text(0.5, 0.5, f'Significance Plot\nError: {str(e)[:50]}...',
                    ha='center', va='center', transform=ax.transAxes)
            ax.set_title('Statistical Significance Matrix')




import os
import json
import pickle
from pathlib import Path
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
import seaborn as sns
import numpy as np
import pandas as pd
from datetime import datetime


# =================== RESULT MANAGER CLASS ===================

class EnhancedResultManager:
    """Gelişmiş sonuç yönetimi - mevcut kodunuza eklenir"""

    def __init__(self, base_dir="ml_pipeline_results"):
        self.base_dir = Path(base_dir)
        self.timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        self.session_dir = self.base_dir / f"session_{self.timestamp}"
        self.create_directory_structure()

    # EnhancedResultManager sınıfına eklenecek metodlar

    def create_feature_distribution_analysis(self, analyzer_results):
        """Feature distribution - MINORITY CLASS FOCUSED ANALYSIS (robust data recovery)"""

        print("\n🔍 Creating MINORITY-CLASS feature distribution analysis...")

        feature_analysis_dir = self.session_dir / "feature_analysis"
        feature_analysis_dir.mkdir(parents=True, exist_ok=True)

        analysis_count = 0
        skipped_count = 0
        dataset_summaries = {}

        def _to_numpy(x):
            if x is None:
                return None
            if isinstance(x, pd.DataFrame):
                return x.values
            return np.asarray(x)

        def _derive_original_minority(result):
            """Try best-effort to get original minority samples"""
            # 1) direct
            omin = result.get('original_minority_data')
            olab = result.get('original_minority_labels')
            if omin is not None:
                return _to_numpy(omin), _to_numpy(olab)

            # 2) from trial_results[0]
            tr = result.get('trial_results')
            if tr and isinstance(tr, list) and len(tr) > 0:
                omin = tr[0].get('original_minority_data')
                olab = tr[0].get('original_minority_labels')
                if omin is not None:
                    return _to_numpy(omin), _to_numpy(olab)

            # 3) from original_data + original_labels
            X = result.get('original_data')
            y = result.get('original_labels')
            X = _to_numpy(X)
            y = _to_numpy(y)
            if X is not None and y is not None:
                try:
                    y_int = y.astype(int)
                    minority_class = np.argmin(np.bincount(y_int))
                    idx = np.where(y_int == minority_class)[0]
                    return X[idx].copy(), y[idx].copy()
                except:
                    return None, None

            return None, None

        def _derive_synthetic_minority(result, original_minority, original_minority_labels):
            """Try best-effort to get synthetic minority samples"""
            # 1) direct
            smin = result.get('synthetic_minority_data')
            slab = result.get('synthetic_minority_labels')
            if smin is not None:
                return _to_numpy(smin), _to_numpy(slab)

            # 2) from trial_results[0]
            tr = result.get('trial_results')
            if tr and isinstance(tr, list) and len(tr) > 0:
                smin = tr[0].get('synthetic_minority_data')
                slab = tr[0].get('synthetic_minority_labels')
                if smin is not None:
                    return _to_numpy(smin), _to_numpy(slab)

            # 3) derive from balanced_data - original_minority (works for SMOTE-like too)
            Xb = _to_numpy(result.get('balanced_data'))
            yb = _to_numpy(result.get('balanced_labels'))

            if Xb is None or yb is None or original_minority is None or original_minority_labels is None:
                return None, None

            try:
                yb_int = yb.astype(int)
                # minority class is the class of original minority labels
                yomin_int = _to_numpy(original_minority_labels).astype(int)
                minority_class = int(np.bincount(yomin_int).argmax())  # should be same label
                bmin_idx = np.where(yb_int == minority_class)[0]
                Xb_min = Xb[bmin_idx]

                # Remove "original" points approximately: hash by rounding
                # (tolerant matching; avoids float noise)
                dec = 6

                def _hash_rows(A):
                    A = np.round(A, dec)
                    return {tuple(row) for row in A}

                orig_set = _hash_rows(original_minority)
                synth_rows = []
                for row in np.round(Xb_min, dec):
                    t = tuple(row)
                    if t not in orig_set:
                        synth_rows.append(row)

                if len(synth_rows) == 0:
                    return None, None

                synth = np.asarray(synth_rows, dtype=float)
                synth_labels = np.full((synth.shape[0],), minority_class, dtype=yb_int.dtype)
                return synth, synth_labels
            except:
                return None, None

        for idx, result in enumerate(analyzer_results.experiment_summary):
            dataset_name = result.get('dataset_name', 'unknown')
            balancer_name = result.get('balancer_name', 'unknown')

            print(
                f"  📊 [{idx + 1}/{len(analyzer_results.experiment_summary)}] Analyzing: {dataset_name} + {balancer_name}")

            try:
                original_minority, original_minority_labels = _derive_original_minority(result)
                synthetic_minority, synthetic_minority_labels = _derive_synthetic_minority(
                    result, original_minority, original_minority_labels
                )

                if original_minority is None:
                    print("     ⚠️ SKIP: No original minority data (cannot derive)")
                    skipped_count += 1
                    continue

                if synthetic_minority is None:
                    print("     ⚠️ SKIP: No synthetic minority data (cannot derive)")
                    skipped_count += 1
                    continue

                print(f"     ✓ Original minority shape: {original_minority.shape}")
                print(f"     ✓ Synthetic minority shape: {synthetic_minority.shape}")

                # Feature count kontrolü
                if original_minority.shape[1] != synthetic_minority.shape[1]:
                    print(
                        f"     ❌ SKIP: Feature mismatch ({original_minority.shape[1]} vs {synthetic_minority.shape[1]})")
                    skipped_count += 1
                    continue

                # Feature names
                feature_names = result.get('feature_names')
                if feature_names is None or len(feature_names) == 0:
                    n_features = original_minority.shape[1]
                    feature_names = [f'Feature_{i}' for i in range(n_features)]

                print(f"     ✓ Using {len(feature_names)} features")

                dist_analyzer = FeatureDistributionAnalyzer(
                    original_minority,
                    synthetic_minority,
                    feature_names
                )

                combo_name = f"{dataset_name}_{balancer_name}".replace(' ', '_').replace('(', '').replace(')', '')
                combo_dir = feature_analysis_dir / combo_name
                combo_dir.mkdir(parents=True, exist_ok=True)

                print(f"     📁 Output dir: {combo_dir.name}")

                # 1) Distribution metrics
                print("     🔍 Analyzing MINORITY CLASS distributions...")
                distribution_metrics = dist_analyzer.analyze_feature_distributions()
                dist_df = pd.DataFrame(distribution_metrics).T
                csv_path = combo_dir / "minority_feature_distribution_metrics.csv"
                dist_df.to_csv(csv_path)
                print(f"       ✅ Saved: {csv_path.name}")

                # 2) Correlation metrics
                print("     🔗 Analyzing MINORITY CLASS correlations...")
                correlation_metrics = dist_analyzer.analyze_correlation_preservation()

                json_path = combo_dir / "minority_correlation_preservation_metrics.json"
                json_safe_metrics = {}
                for k, v in correlation_metrics.items():
                    if k == 'pairwise_comparisons':
                        continue
                    elif isinstance(v, np.ndarray):
                        json_safe_metrics[k] = v.tolist()
                    elif isinstance(v, (np.integer, np.floating)):
                        json_safe_metrics[k] = float(v)
                    else:
                        json_safe_metrics[k] = v

                with open(json_path, 'w') as f:
                    json.dump(json_safe_metrics, f, indent=2)
                print(f"       ✅ Saved: {json_path.name}")

                if 'pairwise_comparisons' in correlation_metrics:
                    pairwise_df = pd.DataFrame(correlation_metrics['pairwise_comparisons'])
                    pairwise_path = combo_dir / "minority_pairwise_correlation_comparisons.csv"
                    pairwise_df.to_csv(pairwise_path, index=False)
                    print(f"       ✅ Saved: {pairwise_path.name}")

                # 3) Visuals
                print("     🎨 Creating MINORITY CLASS visualizations...")
                try:
                    dist_analyzer.create_feature_distribution_visualizations(str(combo_dir))
                    dist_analyzer.create_correlation_preservation_visualizations(correlation_metrics, str(combo_dir))
                    print("       ✅ Visualizations created")
                except Exception as viz_error:
                    print(f"       ⚠️ Visualization error: {viz_error}")

                # Summary collection
                if dataset_name not in dataset_summaries:
                    dataset_summaries[dataset_name] = []

                summary_entry = {
                    'balancer': balancer_name,
                    'mean_wasserstein': float(
                        np.mean([m['wasserstein_distance'] for m in distribution_metrics.values()])),
                    'mean_ks_statistic': float(np.mean([m['ks_statistic'] for m in distribution_metrics.values()])),
                    'correlation_preservation_score': float(
                        correlation_metrics.get('correlation_preservation_score', 0)),
                    'mean_correlation_error': float(correlation_metrics.get('mean_absolute_correlation_error', 0)),
                    'preservation_rate': float(correlation_metrics.get('preservation_rate', 0)),
                    'original_minority_size': int(original_minority.shape[0]),
                    'synthetic_minority_size': int(synthetic_minority.shape[0]),
                }
                dataset_summaries[dataset_name].append(summary_entry)

                analysis_count += 1
                print(f"     ✅ COMPLETE: {dataset_name} + {balancer_name}")

            except Exception as e:
                print(f"     ❌ ERROR: {dataset_name} + {balancer_name}")
                print(f"        {str(e)}")
                import traceback
                traceback.print_exc()
                continue

        print(f"\n  📊 MINORITY CLASS ANALYSIS SUMMARY:")
        print(f"     ✅ Completed: {analysis_count}")
        print(f"     ⚠️  Skipped:   {skipped_count}")

        if analysis_count > 0:
            for dataset_name, summaries in dataset_summaries.items():
                if summaries:
                    try:
                        self._create_dataset_general_comparison(dataset_name, summaries, feature_analysis_dir)
                        print(f"     ✅ General comparison created for: {dataset_name}")
                    except Exception as e:
                        print(f"     ⚠️ Error creating comparison for {dataset_name}: {e}")

            try:
                self._create_feature_analysis_summary_report(feature_analysis_dir, dataset_summaries)
                print(f"  📋 Summary report saved")
            except Exception as e:
                print(f"  ⚠️ Summary report error: {e}")

            print(f"  ✅ MINORITY-CLASS feature analysis saved to: {feature_analysis_dir}")
        else:
            print(f"  ⚠️ No analyses completed")

    def _create_dataset_general_comparison(self, dataset_name, summaries, feature_analysis_dir):
        """Her dataset için tüm balancer'ların genel karşılaştırması"""

        if not summaries or len(summaries) < 2:
            print(f"     ⚠️ Insufficient data for comparison: {dataset_name}")
            return

        # DataFrame oluştur
        df = pd.DataFrame(summaries)

        # Grafikler için klasör
        comparison_dir = feature_analysis_dir / f"{dataset_name.replace(' ', '_')}_general_comparison"
        comparison_dir.mkdir(parents=True, exist_ok=True)

        # ========== GRAFİK 1: Genel Karşılaştırma - 4 Panel ==========
        fig, axes = plt.subplots(2, 2, figsize=(16, 12))

        # 1. Wasserstein Distance Comparison
        ax1 = axes[0, 0]
        balancers = df['balancer'].values
        wasserstein = df['mean_wasserstein'].values
        colors = plt.cm.viridis(np.linspace(0.2, 0.8, len(balancers)))

        bars1 = ax1.bar(range(len(balancers)), wasserstein, color=colors, alpha=0.8, edgecolor='black')
        ax1.set_xticks(range(len(balancers)))
        ax1.set_xticklabels([b[:10] for b in balancers], rotation=45, ha='right')
        ax1.set_ylabel('Mean Wasserstein Distance')
        ax1.set_title('Distribution Preservation\n(Lower = Better)', fontweight='bold')
        ax1.grid(True, alpha=0.3, axis='y')

        # Değerleri ekle
        for i, (bar, val) in enumerate(zip(bars1, wasserstein)):
            ax1.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.01,
                     f'{val:.3f}', ha='center', va='bottom', fontsize=9, fontweight='bold')

        # Best balancer işaretle
        best_idx = np.argmin(wasserstein)
        bars1[best_idx].set_edgecolor('gold')
        bars1[best_idx].set_linewidth(3)
        ax1.text(best_idx, wasserstein[best_idx] + 0.02, '⭐ BEST',
                 ha='center', va='bottom', fontweight='bold', fontsize=10, color='gold')

        # 2. Correlation Preservation Score
        ax2 = axes[0, 1]
        corr_scores = df['correlation_preservation_score'].values
        colors2 = plt.cm.RdYlGn(np.linspace(0.3, 0.9, len(balancers)))

        bars2 = ax2.bar(range(len(balancers)), corr_scores, color=colors2, alpha=0.8, edgecolor='black')
        ax2.set_xticks(range(len(balancers)))
        ax2.set_xticklabels([b[:10] for b in balancers], rotation=45, ha='right')
        ax2.set_ylabel('Correlation Preservation Score')
        ax2.set_title('Correlation Preservation\n(Higher = Better)', fontweight='bold')
        ax2.set_ylim([0, 1.0])
        ax2.axhline(y=0.9, color='green', linestyle='--', alpha=0.7, label='Excellent (>0.9)')
        ax2.axhline(y=0.8, color='orange', linestyle='--', alpha=0.7, label='Good (>0.8)')
        ax2.legend(fontsize=8)
        ax2.grid(True, alpha=0.3, axis='y')

        # Değerleri ekle
        for bar, val in zip(bars2, corr_scores):
            ax2.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.01,
                     f'{val:.3f}', ha='center', va='bottom', fontsize=9, fontweight='bold')

        # Best balancer işaretle
        best_corr_idx = np.argmax(corr_scores)
        bars2[best_corr_idx].set_edgecolor('gold')
        bars2[best_corr_idx].set_linewidth(3)
        ax2.text(best_corr_idx, corr_scores[best_corr_idx] + 0.02, '⭐ BEST',
                 ha='center', va='bottom', fontweight='bold', fontsize=10, color='gold')

        # 3. Combined Quality Score (Composite)
        ax3 = axes[1, 0]
        # Normalize edilmiş skorlar (0-1 arası)
        norm_wasserstein = 1 - (wasserstein - wasserstein.min()) / (wasserstein.max() - wasserstein.min() + 1e-10)
        norm_corr = corr_scores

        # Composite score (50% distribution + 50% correlation)
        composite_score = 0.5 * norm_wasserstein + 0.5 * norm_corr

        colors3 = plt.cm.plasma(np.linspace(0.2, 0.8, len(balancers)))
        bars3 = ax3.bar(range(len(balancers)), composite_score, color=colors3, alpha=0.8, edgecolor='black')
        ax3.set_xticks(range(len(balancers)))
        ax3.set_xticklabels([b[:10] for b in balancers], rotation=45, ha='right')
        ax3.set_ylabel('Composite Quality Score')
        ax3.set_title('Overall Quality Score\n(Higher = Better)', fontweight='bold')
        ax3.set_ylim([0, 1.0])
        ax3.grid(True, alpha=0.3, axis='y')

        # Değerleri ekle
        for bar, val in zip(bars3, composite_score):
            ax3.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.01,
                     f'{val:.3f}', ha='center', va='bottom', fontsize=9, fontweight='bold')

        # Best balancer işaretle
        best_comp_idx = np.argmax(composite_score)
        bars3[best_comp_idx].set_edgecolor('gold')
        bars3[best_comp_idx].set_linewidth(3)
        ax3.text(best_comp_idx, composite_score[best_comp_idx] + 0.02, '⭐ BEST',
                 ha='center', va='bottom', fontweight='bold', fontsize=10, color='gold')

        # 4. Radar Chart - Top 3 Balancers
        ax4 = axes[1, 1]

        # Top 3 balancer seç
        top_3_indices = np.argsort(composite_score)[-3:][::-1]

        categories = ['Dist.\nPreserv.', 'Corr.\nPreserv.', 'Preserv.\nRate', 'Low KS\nStat', 'Low Corr.\nError']
        N = len(categories)

        angles = [n / float(N) * 2 * np.pi for n in range(N)]
        angles += angles[:1]

        ax4 = plt.subplot(2, 2, 4, projection='polar')

        for idx in top_3_indices:
            values = [
                norm_wasserstein[idx],
                norm_corr[idx],
                df['preservation_rate'].values[idx],
                1 - (df['mean_ks_statistic'].values[idx] / (df['mean_ks_statistic'].max() + 1e-10)),
                1 - (df['mean_correlation_error'].values[idx] / (df['mean_correlation_error'].max() + 1e-10))
            ]
            values += values[:1]

            ax4.plot(angles, values, 'o-', linewidth=2,
                     label=balancers[idx][:10], alpha=0.8)
            ax4.fill(angles, values, alpha=0.25)

        ax4.set_xticks(angles[:-1])
        ax4.set_xticklabels(categories, fontsize=9)
        ax4.set_ylim(0, 1)
        ax4.set_title('Top 3 Balancers\nMulti-Metric Comparison', fontweight='bold', pad=20)
        ax4.legend(loc='upper right', bbox_to_anchor=(1.3, 1.1), fontsize=8)
        ax4.grid(True)

        plt.suptitle(f'{dataset_name.upper()}\nBALANCER COMPARISON - FEATURE DISTRIBUTION QUALITY',
                     fontsize=16, fontweight='bold', y=0.98)
        plt.tight_layout()

        # Kaydet
        png_path = comparison_dir / f"{dataset_name.replace(' ', '_')}_balancer_comparison.png"
        plt.savefig(png_path, dpi=300, bbox_inches='tight', facecolor='white')
        plt.close()

        print(f"       📊 Saved comparison: {png_path.name}")

        # ========== GRAFİK 2: Detaylı Metrik Karşılaştırması ==========
        fig, axes = plt.subplots(2, 3, figsize=(18, 12))

        # 1. KS Statistic
        ax1 = axes[0, 0]
        ks_stats = df['mean_ks_statistic'].values
        ax1.barh(range(len(balancers)), ks_stats, color='lightcoral', alpha=0.8)
        ax1.set_yticks(range(len(balancers)))
        ax1.set_yticklabels([b[:12] for b in balancers], fontsize=9)
        ax1.set_xlabel('Mean KS Statistic')
        ax1.set_title('Kolmogorov-Smirnov Test\n(Lower = Better)', fontweight='bold')
        ax1.grid(True, alpha=0.3, axis='x')

        # 2. Correlation Error
        ax2 = axes[0, 1]
        corr_errors = df['mean_correlation_error'].values
        ax2.barh(range(len(balancers)), corr_errors, color='lightskyblue', alpha=0.8)
        ax2.set_yticks(range(len(balancers)))
        ax2.set_yticklabels([b[:12] for b in balancers], fontsize=9)
        ax2.set_xlabel('Mean Correlation Error')
        ax2.set_title('Correlation Error\n(Lower = Better)', fontweight='bold')
        ax2.grid(True, alpha=0.3, axis='x')

        # 3. Preservation Rate
        ax3 = axes[0, 2]
        pres_rates = df['preservation_rate'].values * 100
        colors_pres = ['green' if r > 80 else 'orange' if r > 60 else 'red' for r in pres_rates]
        ax3.barh(range(len(balancers)), pres_rates, color=colors_pres, alpha=0.8)
        ax3.set_yticks(range(len(balancers)))
        ax3.set_yticklabels([b[:12] for b in balancers], fontsize=9)
        ax3.set_xlabel('Preservation Rate (%)')
        ax3.set_title('Correlation Preservation Rate\n(Higher = Better)', fontweight='bold')
        ax3.set_xlim([0, 100])
        ax3.grid(True, alpha=0.3, axis='x')

        # 4. Scatter: Distribution vs Correlation
        ax4 = axes[1, 0]
        scatter = ax4.scatter(wasserstein, corr_scores, s=150, c=composite_score,
                              cmap='plasma', alpha=0.8, edgecolors='black', linewidth=2)

        for i, bal in enumerate(balancers):
            ax4.annotate(bal[:8], (wasserstein[i], corr_scores[i]),
                         xytext=(5, 5), textcoords='offset points', fontsize=8)

        ax4.set_xlabel('Mean Wasserstein Distance (Lower = Better)')
        ax4.set_ylabel('Correlation Preservation (Higher = Better)')
        ax4.set_title('Distribution vs Correlation Quality', fontweight='bold')
        ax4.grid(True, alpha=0.3)
        plt.colorbar(scatter, ax=ax4, label='Composite Score')

        # Ideal zone
        ax4.axvline(x=np.percentile(wasserstein, 25), color='green', linestyle='--', alpha=0.5)
        ax4.axhline(y=np.percentile(corr_scores, 75), color='green', linestyle='--', alpha=0.5)

        # 5. Ranking Table
        ax5 = axes[1, 1]
        ax5.axis('off')

        # Sıralama tablosu oluştur
        ranking_data = []
        for i, bal in enumerate(balancers):
            ranking_data.append({
                'Balancer': bal[:15],
                'Comp.Score': f'{composite_score[i]:.3f}',
                'Dist.': f'{norm_wasserstein[i]:.3f}',
                'Corr.': f'{corr_scores[i]:.3f}'
            })

        ranking_df = pd.DataFrame(ranking_data)
        ranking_df = ranking_df.sort_values('Comp.Score', ascending=False)

        table_text = "RANKING TABLE\n" + "=" * 40 + "\n"
        table_text += f"{'Rank':<6}{'Balancer':<17}{'Comp':<8}{'Dist':<8}{'Corr':<8}\n"
        table_text += "-" * 40 + "\n"

        for rank, (_, row) in enumerate(ranking_df.iterrows(), 1):
            medal = "🥇" if rank == 1 else "🥈" if rank == 2 else "🥉" if rank == 3 else f"{rank}."
            table_text += f"{medal:<6}{row['Balancer']:<17}{row['Comp.Score']:<8}{row['Dist.']:<8}{row['Corr.']:<8}\n"

        ax5.text(0.1, 0.9, table_text, transform=ax5.transAxes, fontsize=10,
                 verticalalignment='top', fontfamily='monospace',
                 bbox=dict(boxstyle='round', facecolor='lightyellow', alpha=0.8))

        # 6. Recommendations
        ax6 = axes[1, 2]
        ax6.axis('off')

        best_overall = balancers[best_comp_idx]
        best_dist = balancers[best_idx]
        best_corr = balancers[best_corr_idx]

        recommendations = f"""
    RECOMMENDATIONS FOR {dataset_name.upper()}

    🏆 BEST OVERALL:
       {best_overall}
       - Composite Score: {composite_score[best_comp_idx]:.3f}
       - Balanced performance across metrics

    📊 BEST FOR DISTRIBUTION:
       {best_dist}
       - Wasserstein: {wasserstein[best_idx]:.4f}
       - Excellent feature distribution match

    🔗 BEST FOR CORRELATION:
       {best_corr}
       - Preservation: {corr_scores[best_corr_idx]:.3f}
       - Strong correlation structure retention

    💡 USAGE TIPS:
       • Use {best_overall} for general purposes
       • Use {best_dist} when distribution match is critical
       • Use {best_corr} when relationships matter most
        """

        ax6.text(0.05, 0.95, recommendations, transform=ax6.transAxes, fontsize=10,
                 verticalalignment='top',
                 bbox=dict(boxstyle='round', facecolor='lightblue', alpha=0.8))

        plt.suptitle(f'{dataset_name.upper()}\nDETAILED METRIC COMPARISON',
                     fontsize=16, fontweight='bold', y=0.98)
        plt.tight_layout()

        # Kaydet
        png_path2 = comparison_dir / f"{dataset_name.replace(' ', '_')}_detailed_metrics.png"
        plt.savefig(png_path2, dpi=300, bbox_inches='tight', facecolor='white')
        plt.close()

        print(f"       📊 Saved detailed metrics: {png_path2.name}")

        # CSV özet kaydet
        csv_path = comparison_dir / f"{dataset_name.replace(' ', '_')}_comparison_summary.csv"
        summary_df = pd.DataFrame({
            'Balancer': balancers,
            'Composite_Score': composite_score,
            'Wasserstein_Distance': wasserstein,
            'Correlation_Preservation': corr_scores,
            'KS_Statistic': ks_stats,
            'Correlation_Error': corr_errors,
            'Preservation_Rate': pres_rates / 100
        })
        summary_df = summary_df.sort_values('Composite_Score', ascending=False)
        summary_df.to_csv(csv_path, index=False, float_format='%.6f')

        print(f"       📄 Saved CSV summary: {csv_path.name}")

    def _create_feature_analysis_summary_report(self, feature_analysis_dir, dataset_summaries):
        """Tüm feature distribution analizlerinin özet raporu - WITH DATASET COMPARISONS"""

        report_path = feature_analysis_dir / "feature_analysis_summary_report.txt"

        with open(report_path, 'w', encoding='utf-8') as f:
            f.write("FEATURE DISTRIBUTION & CORRELATION PRESERVATION SUMMARY\n")
            f.write("=" * 70 + "\n\n")

            f.write("OVERVIEW:\n")
            f.write(f"• Total Datasets Analyzed: {len(dataset_summaries)}\n")
            total_comparisons = sum(len(summaries) for summaries in dataset_summaries.values())
            f.write(f"• Total Comparisons: {total_comparisons}\n\n")

            # Her dataset için özet
            for dataset_name, summaries in dataset_summaries.items():
                if not summaries:
                    continue

                f.write(f"\n{'=' * 70}\n")
                f.write(f"DATASET: {dataset_name.upper()}\n")
                f.write(f"{'=' * 70}\n\n")

                df = pd.DataFrame(summaries)

                # Best performers
                best_dist_idx = df['mean_wasserstein'].idxmin()
                best_corr_idx = df['correlation_preservation_score'].idxmax()

                # Composite score hesapla
                norm_wass = 1 - (df['mean_wasserstein'] - df['mean_wasserstein'].min()) / \
                            (df['mean_wasserstein'].max() - df['mean_wasserstein'].min() + 1e-10)
                composite = 0.5 * norm_wass + 0.5 * df['correlation_preservation_score']
                best_overall_idx = composite.idxmax()

                f.write("BEST PERFORMERS:\n")
                f.write(f"• Best Overall: {df.loc[best_overall_idx, 'balancer']}\n")
                f.write(f"  - Composite Score: {composite[best_overall_idx]:.4f}\n\n")

                f.write(f"• Best Distribution Preservation: {df.loc[best_dist_idx, 'balancer']}\n")
                f.write(f"  - Wasserstein Distance: {df.loc[best_dist_idx, 'mean_wasserstein']:.4f}\n\n")

                f.write(f"• Best Correlation Preservation: {df.loc[best_corr_idx, 'balancer']}\n")
                f.write(f"  - Preservation Score: {df.loc[best_corr_idx, 'correlation_preservation_score']:.4f}\n\n")

                # Full ranking
                f.write("FULL RANKING (by Composite Score):\n")
                df['composite_score'] = composite
                df_sorted = df.sort_values('composite_score', ascending=False)

                for rank, (idx, row) in enumerate(df_sorted.iterrows(), 1):
                    medal = "🥇" if rank == 1 else "🥈" if rank == 2 else "🥉" if rank == 3 else f"  {rank}."
                    f.write(f"{medal} {row['balancer']:<25} Score: {row['composite_score']:.4f}\n")

                # Statistics
                f.write(f"\nSTATISTICS:\n")
                f.write(f"• Avg Wasserstein Distance: {df['mean_wasserstein'].mean():.4f}\n")
                f.write(f"• Avg Correlation Preservation: {df['correlation_preservation_score'].mean():.4f}\n")
                f.write(f"• Avg Preservation Rate: {df['preservation_rate'].mean() * 100:.1f}%\n")
                f.write(f"• Best Composite Score: {composite.max():.4f}\n")
                f.write(f"• Worst Composite Score: {composite.min():.4f}\n")

            f.write(f"\n{'=' * 70}\n")
            f.write(f"REPORT GENERATED: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")

        print(f"  📋 Enhanced summary report saved: {report_path}")
    def create_separate_png_analyses(self, analyzer_results):
        """8 ayrı PNG analizi oluştur"""
        if not analyzer_results or not hasattr(analyzer_results, 'experiment_summary'):
            return

        # DataFrame oluştur
        df_data = []
        for result in analyzer_results.experiment_summary:
            df_data.append({
                'Dataset': result.get('dataset_name', ''),
                'Balancer': result.get('balancer_name', ''),
                'Best_Model': result.get('best_model', ''),
                'F1_Score': result.get('f1_score_mean', 0),
                'Accuracy': result.get('accuracy_mean', 0),
                'Precision': result.get('precision_mean', 0),
                'Recall': result.get('recall_mean', 0),
                'Execution_Time': result.get('execution_time_mean', 0),
                'Balance_Improvement': result.get('balance_improvement', 0)
            })

        if not df_data:
            return

        df = pd.DataFrame(df_data)
        png_dir = self.session_dir / "png_analyses"

        # 8 ayrı PNG oluştur
        self._create_png_1_performance_heatmaps(df, png_dir)
        self._create_png_2_balancer_comparison(df, png_dir)
        self._create_png_3_dataset_analysis(df, png_dir)
        self._create_png_4_model_performance(df, png_dir)
        self._create_png_5_execution_time(df, png_dir)
        self._create_png_6_statistical_analysis(analyzer_results, png_dir)
        self._create_png_7_balance_improvement(df, png_dir)
        self._create_png_8_comprehensive_overview(df, png_dir)

        print(f"🖼️ 8 ayrı PNG analizi kaydedildi: {png_dir}")

    def _create_png_1_performance_heatmaps(self, df, png_dir):
        """PNG 1: Performance Heatmaps"""
        fig, axes = plt.subplots(2, 2, figsize=(16, 12))

        # F1-Score Heatmap
        pivot_f1 = df.pivot_table(values='F1_Score', index='Dataset', columns='Balancer', aggfunc='mean')
        sns.heatmap(pivot_f1, annot=True, fmt='.3f', cmap='RdYlGn', ax=axes[0, 0])
        axes[0, 0].set_title('F1-Score Heatmap', fontweight='bold')

        # Accuracy Heatmap
        pivot_acc = df.pivot_table(values='Accuracy', index='Dataset', columns='Balancer', aggfunc='mean')
        sns.heatmap(pivot_acc, annot=True, fmt='.3f', cmap='RdYlGn', ax=axes[0, 1])
        axes[0, 1].set_title('Accuracy Heatmap', fontweight='bold')

        # Precision Heatmap
        pivot_prec = df.pivot_table(values='Precision', index='Dataset', columns='Balancer', aggfunc='mean')
        sns.heatmap(pivot_prec, annot=True, fmt='.3f', cmap='RdYlGn', ax=axes[1, 0])
        axes[1, 0].set_title('Precision Heatmap', fontweight='bold')

        # Recall Heatmap
        pivot_rec = df.pivot_table(values='Recall', index='Dataset', columns='Balancer', aggfunc='mean')
        sns.heatmap(pivot_rec, annot=True, fmt='.3f', cmap='RdYlGn', ax=axes[1, 1])
        axes[1, 1].set_title('Recall Heatmap', fontweight='bold')

        plt.suptitle('PERFORMANCE HEATMAPS', fontsize=14, fontweight='bold')
        plt.tight_layout()
        plt.savefig(png_dir / "01_performance_heatmaps.png", dpi=300, bbox_inches='tight')
        plt.close()

    def _create_png_2_balancer_comparison(self, df, png_dir):
        """PNG 2: Balancer Comparison"""
        fig, axes = plt.subplots(2, 2, figsize=(16, 12))

        # F1-Score Comparison
        balancer_f1 = df.groupby('Balancer')['F1_Score'].agg(['mean', 'std']).sort_values('mean', ascending=False)
        balancer_f1['mean'].plot(kind='bar', ax=axes[0, 0], color='skyblue', alpha=0.8,
                                 yerr=balancer_f1['std'], capsize=5)
        axes[0, 0].set_title('Balancer F1-Score Comparison', fontweight='bold')
        axes[0, 0].tick_params(axis='x', rotation=45)

        # Execution Time
        time_data = df.groupby('Balancer')['Execution_Time'].mean().sort_values()
        time_data.plot(kind='barh', ax=axes[0, 1], color='orange', alpha=0.8)
        axes[0, 1].set_title('Execution Time by Balancer', fontweight='bold')

        # Win Rate
        best_per_dataset = df.loc[df.groupby('Dataset')['F1_Score'].idxmax()]
        win_counts = best_per_dataset['Balancer'].value_counts()
        win_counts.plot(kind='pie', ax=axes[1, 0], autopct='%1.1f%%')
        axes[1, 0].set_title('Balancer Win Rate', fontweight='bold')

        # Accuracy Comparison
        balancer_acc = df.groupby('Balancer')['Accuracy'].mean().sort_values(ascending=False)
        balancer_acc.plot(kind='bar', ax=axes[1, 1], color='lightgreen', alpha=0.8)
        axes[1, 1].set_title('Balancer Accuracy Comparison', fontweight='bold')
        axes[1, 1].tick_params(axis='x', rotation=45)

        plt.suptitle('BALANCER COMPARISON', fontsize=14, fontweight='bold')
        plt.tight_layout()
        plt.savefig(png_dir / "02_balancer_comparison.png", dpi=300, bbox_inches='tight')
        plt.close()

    def _create_png_3_dataset_analysis(self, df, png_dir):
        """PNG 3: Dataset Analysis"""
        fig, axes = plt.subplots(2, 2, figsize=(16, 12))

        # Dataset Difficulty
        dataset_diff = df.groupby('Dataset')['F1_Score'].agg(['mean', 'std']).sort_values('mean')
        dataset_diff['mean'].plot(kind='bar', ax=axes[0, 0], color='coral', alpha=0.8,
                                  yerr=dataset_diff['std'], capsize=5)
        axes[0, 0].set_title('Dataset Difficulty (Lower F1 = Harder)', fontweight='bold')
        axes[0, 0].tick_params(axis='x', rotation=45)

        # Dataset Performance Distribution
        df.boxplot(column='F1_Score', by='Dataset', ax=axes[0, 1])
        axes[0, 1].set_title('F1-Score Distribution by Dataset', fontweight='bold')

        # Best Balancer per Dataset
        best_combinations = df.loc[df.groupby('Dataset')['F1_Score'].idxmax()]
        datasets = best_combinations['Dataset'].tolist()
        balancers = best_combinations['Balancer'].tolist()
        scores = best_combinations['F1_Score'].tolist()

        y_pos = range(len(datasets))
        axes[1, 0].barh(y_pos, scores, color='gold', alpha=0.8)
        axes[1, 0].set_yticks(y_pos)
        axes[1, 0].set_yticklabels([f"{d}\n({b})" for d, b in zip(datasets, balancers)])
        axes[1, 0].set_title('Best Performance per Dataset', fontweight='bold')

        # Dataset Processing Time
        dataset_time = df.groupby('Dataset')['Execution_Time'].mean().sort_values(ascending=False)
        dataset_time.plot(kind='bar', ax=axes[1, 1], color='purple', alpha=0.8)
        axes[1, 1].set_title('Processing Time by Dataset', fontweight='bold')
        axes[1, 1].tick_params(axis='x', rotation=45)

        plt.suptitle('DATASET ANALYSIS', fontsize=14, fontweight='bold')
        plt.tight_layout()
        plt.savefig(png_dir / "03_dataset_analysis.png", dpi=300, bbox_inches='tight')
        plt.close()

    def _create_png_4_model_performance(self, df, png_dir):
        """PNG 4: Model Performance"""
        fig, axes = plt.subplots(2, 2, figsize=(16, 12))

        # Model Distribution
        model_dist = df['Best_Model'].value_counts()
        colors = plt.cm.Set3(range(len(model_dist)))
        model_dist.plot(kind='pie', ax=axes[0, 0], autopct='%1.1f%%', colors=colors)
        axes[0, 0].set_title('Best Model Distribution', fontweight='bold')

        # Model Performance by Dataset
        model_dataset = df.pivot_table(values='F1_Score', index='Dataset', columns='Best_Model', aggfunc='mean')
        sns.heatmap(model_dataset, annot=True, fmt='.3f', cmap='RdYlGn', ax=axes[0, 1])
        axes[0, 1].set_title('Model Performance by Dataset', fontweight='bold')

        # Model Performance by Balancer
        model_balancer = df.pivot_table(values='F1_Score', index='Balancer', columns='Best_Model', aggfunc='mean')
        sns.heatmap(model_balancer, annot=True, fmt='.3f', cmap='RdYlGn', ax=axes[1, 0])
        axes[1, 0].set_title('Model Performance by Balancer', fontweight='bold')

        # Overall Model Performance
        model_overall = df.groupby('Best_Model')['F1_Score'].agg(['mean', 'std']).sort_values('mean', ascending=False)
        model_overall['mean'].plot(kind='bar', ax=axes[1, 1], color='lightcyan', alpha=0.8,
                                   yerr=model_overall['std'], capsize=5)
        axes[1, 1].set_title('Overall Model Performance', fontweight='bold')
        axes[1, 1].tick_params(axis='x', rotation=45)

        plt.suptitle('MODEL PERFORMANCE ANALYSIS', fontsize=14, fontweight='bold')
        plt.tight_layout()
        plt.savefig(png_dir / "04_model_performance.png", dpi=300, bbox_inches='tight')
        plt.close()

    def _create_png_5_execution_time(self, df, png_dir):
        """PNG 5: Execution Time Analysis"""
        fig, axes = plt.subplots(2, 2, figsize=(16, 12))

        # Time vs Performance Scatter
        scatter = axes[0, 0].scatter(df['Execution_Time'], df['F1_Score'],
                                     c=df['Balance_Improvement'], cmap='coolwarm', alpha=0.7, s=100)
        axes[0, 0].set_xlabel('Execution Time (seconds)')
        axes[0, 0].set_ylabel('F1-Score')
        axes[0, 0].set_title('Performance vs Execution Time', fontweight='bold')
        plt.colorbar(scatter, ax=axes[0, 0], label='Balance Improvement')

        # Time Distribution
        axes[0, 1].hist(df['Execution_Time'], bins=15, alpha=0.7, color='orange', edgecolor='black')
        axes[0, 1].axvline(df['Execution_Time'].mean(), color='red', linestyle='--',
                           label=f'Mean: {df["Execution_Time"].mean():.1f}s')
        axes[0, 1].set_xlabel('Execution Time (seconds)')
        axes[0, 1].set_ylabel('Frequency')
        axes[0, 1].set_title('Execution Time Distribution', fontweight='bold')
        axes[0, 1].legend()

        # Efficiency Analysis (F1/Time)
        df_copy = df.copy()
        df_copy['Efficiency'] = df_copy['F1_Score'] / (df_copy['Execution_Time'] + 1)
        efficiency_by_balancer = df_copy.groupby('Balancer')['Efficiency'].mean().sort_values(ascending=False)
        efficiency_by_balancer.plot(kind='bar', ax=axes[1, 0], color='gold', alpha=0.8)
        axes[1, 0].set_title('Efficiency by Balancer (F1/Time)', fontweight='bold')
        axes[1, 0].tick_params(axis='x', rotation=45)

        # Time by Dataset
        time_by_dataset = df.groupby('Dataset')['Execution_Time'].mean().sort_values(ascending=False)
        time_by_dataset.plot(kind='barh', ax=axes[1, 1], color='lightblue', alpha=0.8)
        axes[1, 1].set_title('Execution Time by Dataset', fontweight='bold')

        plt.suptitle('EXECUTION TIME ANALYSIS', fontsize=14, fontweight='bold')
        plt.tight_layout()
        plt.savefig(png_dir / "05_execution_time_analysis.png", dpi=300, bbox_inches='tight')
        plt.close()

    def _create_png_6_statistical_analysis(self, analyzer_results, png_dir):
        """PNG 6: Statistical Analysis"""
        fig, axes = plt.subplots(2, 2, figsize=(16, 12))

        # Statistical Significance Analysis
        if hasattr(analyzer_results, 'statistical_comparisons') and analyzer_results.statistical_comparisons:
            significance_data = []
            for dataset, comparisons in analyzer_results.statistical_comparisons.items():
                for comp_name, comp_results in comparisons.items():
                    sig_count = sum(1 for result in comp_results.values()
                                    if isinstance(result, dict) and result.get('significant', False))
                    total_count = len([r for r in comp_results.values() if isinstance(r, dict)])
                    if total_count > 0:
                        significance_data.append({
                            'Comparison': comp_name.replace('_vs_', ' vs '),
                            'Significance_Rate': sig_count / total_count
                        })

            if significance_data:
                sig_df = pd.DataFrame(significance_data)
                sig_by_comp = sig_df.groupby('Comparison')['Significance_Rate'].mean().sort_values(ascending=False)
                sig_by_comp.plot(kind='bar', ax=axes[0, 0], color='green', alpha=0.8)
                axes[0, 0].set_title('Statistical Significance Rate', fontweight='bold')
                axes[0, 0].tick_params(axis='x', rotation=45)
                axes[0, 0].set_ylabel('Significance Rate')

        # Performance Distribution
        if hasattr(analyzer_results, 'experiment_summary'):
            f1_scores = [r.get('f1_score_mean', 0) for r in analyzer_results.experiment_summary]
            axes[0, 1].hist(f1_scores, bins=15, alpha=0.7, color='skyblue', edgecolor='black')
            axes[0, 1].axvline(np.mean(f1_scores), color='red', linestyle='--',
                               label=f'Mean: {np.mean(f1_scores):.3f}')
            axes[0, 1].set_xlabel('F1-Score')
            axes[0, 1].set_ylabel('Frequency')
            axes[0, 1].set_title('F1-Score Distribution', fontweight='bold')
            axes[0, 1].legend()

            # Correlation Analysis
            df_data = []
            for result in analyzer_results.experiment_summary:
                df_data.append({
                    'F1_Score': result.get('f1_score_mean', 0),
                    'Accuracy': result.get('accuracy_mean', 0),
                    'Precision': result.get('precision_mean', 0),
                    'Recall': result.get('recall_mean', 0),
                    'Execution_Time': result.get('execution_time_mean', 0)
                })

            if df_data:
                corr_df = pd.DataFrame(df_data)
                correlation_matrix = corr_df.corr()
                sns.heatmap(correlation_matrix, annot=True, fmt='.2f', cmap='RdBu_r', ax=axes[1, 0])
                axes[1, 0].set_title('Metric Correlation Matrix', fontweight='bold')

        # Performance Variance Analysis
        if hasattr(analyzer_results, 'experiment_summary'):
            variance_data = []
            for result in analyzer_results.experiment_summary:
                variance_data.append({
                    'Balancer': result.get('balancer_name', ''),
                    'F1_Std': result.get('f1_score_std', 0)
                })

            if variance_data:
                var_df = pd.DataFrame(variance_data)
                var_by_balancer = var_df.groupby('Balancer')['F1_Std'].mean().sort_values()
                var_by_balancer.plot(kind='bar', ax=axes[1, 1], color='lightcoral', alpha=0.8)
                axes[1, 1].set_title('Performance Consistency (Lower = More Consistent)', fontweight='bold')
                axes[1, 1].tick_params(axis='x', rotation=45)
                axes[1, 1].set_ylabel('F1-Score Std Dev')

        plt.suptitle('STATISTICAL ANALYSIS', fontsize=14, fontweight='bold')
        plt.tight_layout()
        plt.savefig(png_dir / "06_statistical_analysis.png", dpi=300, bbox_inches='tight')
        plt.close()

    def _create_png_7_balance_improvement(self, df, png_dir):
        """PNG 7: Balance Improvement Analysis"""
        fig, axes = plt.subplots(2, 2, figsize=(16, 12))

        # Balance improvement by balancer
        balance_by_balancer = df.groupby('Balancer')['Balance_Improvement'].agg(['mean', 'std']).sort_values('mean',
                                                                                                             ascending=False)
        balance_by_balancer['mean'].plot(kind='bar', ax=axes[0, 0], color='green', alpha=0.8,
                                         yerr=balance_by_balancer['std'], capsize=5)
        axes[0, 0].set_title('Balance Improvement by Balancer', fontweight='bold')
        axes[0, 0].tick_params(axis='x', rotation=45)

        # Balance improvement vs performance
        axes[0, 1].scatter(df['Balance_Improvement'], df['F1_Score'], alpha=0.7, s=100, color='purple')
        axes[0, 1].set_xlabel('Balance Improvement')
        axes[0, 1].set_ylabel('F1-Score')
        axes[0, 1].set_title('Balance Improvement vs Performance', fontweight='bold')

        # Balance improvement distribution
        axes[1, 0].hist(df['Balance_Improvement'], bins=15, alpha=0.7, color='lightgreen', edgecolor='black')
        axes[1, 0].axvline(df['Balance_Improvement'].mean(), color='red', linestyle='--',
                           label=f'Mean: {df["Balance_Improvement"].mean():.3f}')
        axes[1, 0].set_xlabel('Balance Improvement')
        axes[1, 0].set_ylabel('Frequency')
        axes[1, 0].set_title('Balance Improvement Distribution', fontweight='bold')
        axes[1, 0].legend()

        # Balance improvement heatmap
        balance_heatmap = df.pivot_table(values='Balance_Improvement', index='Dataset', columns='Balancer',
                                         aggfunc='mean')
        sns.heatmap(balance_heatmap, annot=True, fmt='.3f', cmap='RdYlGn', ax=axes[1, 1])
        axes[1, 1].set_title('Balance Improvement Heatmap', fontweight='bold')

        plt.suptitle('BALANCE IMPROVEMENT ANALYSIS', fontsize=14, fontweight='bold')
        plt.tight_layout()
        plt.savefig(png_dir / "07_balance_improvement_analysis.png", dpi=300, bbox_inches='tight')
        plt.close()

    def _create_png_8_comprehensive_overview(self, df, png_dir):
        """PNG 8: Comprehensive Overview"""
        fig, axes = plt.subplots(2, 3, figsize=(18, 12))

        # Top 10 Combinations
        top_10 = df.nlargest(10, 'F1_Score')
        combo_labels = [f"{row['Dataset'][:8]}+{row['Balancer'][:8]}" for _, row in top_10.iterrows()]
        y_pos = range(len(top_10))
        axes[0, 0].barh(y_pos, top_10['F1_Score'], color='gold', alpha=0.8)
        axes[0, 0].set_yticks(y_pos)
        axes[0, 0].set_yticklabels(combo_labels, fontsize=8)
        axes[0, 0].set_title('Top 10 Best Combinations', fontweight='bold')

        # Metric Comparison
        metrics = ['F1_Score', 'Accuracy', 'Precision', 'Recall']
        metric_means = [df[metric].mean() for metric in metrics]
        axes[0, 1].bar(metrics, metric_means, color=['skyblue', 'lightgreen', 'orange', 'pink'], alpha=0.8)
        axes[0, 1].set_title('Average Metric Performance', fontweight='bold')
        for i, v in enumerate(metric_means):
            axes[0, 1].text(i, v + 0.01, f'{v:.3f}', ha='center', fontweight='bold')

        # Summary Statistics
        axes[0, 2].axis('off')
        summary_text = f"""
    ANALYSIS SUMMARY

    Total Experiments: {len(df)}
    Best F1-Score: {df['F1_Score'].max():.4f}
    Average F1-Score: {df['F1_Score'].mean():.4f}
    Best Accuracy: {df['Accuracy'].max():.4f}
    Datasets: {df['Dataset'].nunique()}
    Balancers: {df['Balancer'].nunique()}
    Models: {df['Best_Model'].nunique()}

    Generated: {datetime.now().strftime('%Y-%m-%d %H:%M')}
        """
        axes[0, 2].text(0.1, 0.9, summary_text, transform=axes[0, 2].transAxes, fontsize=11,
                        verticalalignment='top', bbox=dict(boxstyle='round', facecolor='lightblue', alpha=0.8))

        # Dataset-Balancer Winners
        best_per_dataset = df.loc[df.groupby('Dataset')['F1_Score'].idxmax()]
        dataset_balancer = best_per_dataset.set_index('Dataset')['Balancer']
        balancer_counts = dataset_balancer.value_counts()
        balancer_counts.plot(kind='pie', ax=axes[1, 0], autopct='%1.0f%%')
        axes[1, 0].set_title('Best Balancer per Dataset', fontweight='bold')

        # Performance Trends
        df_temp = df.copy()
        df_temp['Efficiency'] = df_temp['F1_Score'] / (df_temp['Execution_Time'] + 1)
        axes[1, 1].scatter(df_temp['Efficiency'], df_temp['F1_Score'], alpha=0.7, s=100, color='blue')
        axes[1, 1].set_xlabel('Efficiency (F1/Time)')
        axes[1, 1].set_ylabel('F1-Score')
        axes[1, 1].set_title('Performance vs Efficiency', fontweight='bold')

        # Key Insights
        axes[1, 2].axis('off')
        best_balancer = df.groupby('Balancer')['F1_Score'].mean().idxmax()
        best_score = df.groupby('Balancer')['F1_Score'].mean().max()
        fastest_balancer = df.groupby('Balancer')['Execution_Time'].mean().idxmin()
        fastest_time = df.groupby('Balancer')['Execution_Time'].mean().min()

        insights_text = f"""
    KEY INSIGHTS

    🏆 Best Balancer:
    {best_balancer}
    Avg F1: {best_score:.4f}

    ⚡ Fastest Balancer:
    {fastest_balancer}
    Avg Time: {fastest_time:.1f}s

    📈 Performance Range:
    {df['F1_Score'].min():.3f} - {df['F1_Score'].max():.3f}

    ⏱️ Time Range:
    {df['Execution_Time'].min():.1f}s - {df['Execution_Time'].max():.1f}s
        """
        axes[1, 2].text(0.1, 0.9, insights_text, transform=axes[1, 2].transAxes, fontsize=11,
                        verticalalignment='top', bbox=dict(boxstyle='round', facecolor='lightyellow', alpha=0.8))

        plt.suptitle('COMPREHENSIVE ANALYSIS OVERVIEW', fontsize=16, fontweight='bold')
        plt.tight_layout()
        plt.savefig(png_dir / "08_comprehensive_overview.png", dpi=300, bbox_inches='tight')
        plt.close()

    def generate_general_evaluation(self, analyzer_results):
        """Genel değerlendirme raporu oluştur"""
        eval_dir = self.session_dir / "general_evaluation"

        # Özet CSV
        if hasattr(analyzer_results, 'experiment_summary'):
            summary_df = pd.DataFrame([
                {
                    'Dataset': r.get('dataset_name', ''),
                    'Balancer': r.get('balancer_name', ''),
                    'Best_Model': r.get('best_model', ''),
                    'F1_Score': r.get('f1_score_mean', 0),
                    'Accuracy': r.get('accuracy_mean', 0),
                    'Execution_Time': r.get('execution_time_mean', 0)
                }
                for r in analyzer_results.experiment_summary
            ])
            summary_df.to_csv(eval_dir / "general_summary.csv", index=False)

        # Ranking raporu
        ranking_path = eval_dir / "performance_ranking.txt"
        with open(ranking_path, 'w', encoding='utf-8') as f:
            f.write("PERFORMANCE RANKING REPORT\n")
            f.write("=" * 50 + "\n\n")

            if hasattr(analyzer_results, 'experiment_summary') and analyzer_results.experiment_summary:
                sorted_results = sorted(analyzer_results.experiment_summary,
                                        key=lambda x: x.get('f1_score_mean', 0), reverse=True)

                f.write("TOP 10 BEST COMBINATIONS:\n")
                for i, result in enumerate(sorted_results[:10], 1):
                    f.write(f"{i:2d}. {result.get('dataset_name', ''):<15} + ")
                    f.write(f"{result.get('balancer_name', ''):<20}: ")
                    f.write(f"F1={result.get('f1_score_mean', 0):.4f}\n")

            f.write(f"\nGenerated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")

        print(f"📋 Genel değerlendirme kaydedildi: {eval_dir}")
    def create_directory_structure(self):
        """Klasör yapısını oluştur"""
        directories = [
            self.session_dir / "svm",
            self.session_dir / "logistic",
            self.session_dir / "knn",
            self.session_dir / "random_forest",
            self.session_dir / "decision_tree",
            self.session_dir / "general_evaluation",
            self.session_dir / "optuna_params",
            self.session_dir / "png_analyses"
        ]

        for directory in directories:
            directory.mkdir(parents=True, exist_ok=True)

        print(f"📁 Klasör yapısı oluşturuldu: {self.session_dir}")

    def save_classifier_results_auto(self, model_name, model_results, dataset_name, balancer_name, trial_num=None):
        """Her sınıflandırıcı için otomatik dosya kaydetme"""
        classifier_dir = self.session_dir / model_name.lower()

        # CSV için satır oluştur
        result_row = {
            'Dataset': dataset_name,
            'Balancer': balancer_name,
            'Trial': trial_num if trial_num else 1,
            'Accuracy': model_results.get('accuracy', 0),
            'Precision': model_results.get('precision', 0),
            'Recall': model_results.get('recall', 0),
            'F1_Score': model_results.get('f1_score', 0),
            'Training_Time': model_results.get('training_time', 0),
            'AUC': model_results.get('auc_score', 0) if 'auc_score' in model_results else 0,
            'Timestamp': datetime.now().strftime('%Y-%m-%d %H:%M:%S')
        }

        # CSV dosyasına ekle (append mode)
        csv_path = classifier_dir / f"{model_name}_detailed_results.csv"
        df_new = pd.DataFrame([result_row])

        if csv_path.exists():
            df_existing = pd.read_csv(csv_path)
            df_combined = pd.concat([df_existing, df_new], ignore_index=True)
            df_combined.to_csv(csv_path, index=False)
        else:
            df_new.to_csv(csv_path, index=False)

        # Özet JSON güncelle
        self._update_classifier_summary(model_name, result_row)

        print(f"📊 {model_name} sonucu kaydedildi: {dataset_name} + {balancer_name}")

    def _update_classifier_summary(self, model_name, result_row):
        """Classifier özet JSON'ını güncelle"""
        classifier_dir = self.session_dir / model_name.lower()
        summary_path = classifier_dir / f"{model_name}_summary.json"

        # Mevcut özeti yükle veya yeni oluştur
        if summary_path.exists():
            with open(summary_path, 'r') as f:
                summary = json.load(f)
        else:
            summary = {
                'classifier': model_name,
                'total_experiments': 0,
                'best_f1_score': 0,
                'best_accuracy': 0,
                'average_f1_score': 0,
                'average_accuracy': 0,
                'total_training_time': 0,
                'results_history': []
            }

        # Yeni sonucu ekle
        summary['total_experiments'] += 1
        summary['results_history'].append(result_row)

        # İstatistikleri güncelle
        all_f1_scores = [r['F1_Score'] for r in summary['results_history']]
        all_accuracies = [r['Accuracy'] for r in summary['results_history']]
        all_times = [r['Training_Time'] for r in summary['results_history']]

        summary['best_f1_score'] = max(all_f1_scores)
        summary['best_accuracy'] = max(all_accuracies)
        summary['average_f1_score'] = np.mean(all_f1_scores)
        summary['average_accuracy'] = np.mean(all_accuracies)
        summary['total_training_time'] = sum(all_times)
        summary['last_updated'] = datetime.now().strftime('%Y-%m-%d %H:%M:%S')

        # Kaydet
        with open(summary_path, 'w') as f:
            json.dump(summary, f, indent=2)
    def save_optuna_parameters(self, balancer_id, best_params, best_score):
        """Optuna parametrelerini kaydet"""
        if not best_params:
            return

        balancer_name = DataBalancerFactory.get_available_balancers().get(balancer_id, f"Balancer_{balancer_id}")

        optuna_data = {
            'balancer_id': balancer_id,
            'balancer_name': balancer_name,
            'best_params': best_params,
            'best_score': best_score,
            'timestamp': self.timestamp
        }

        json_path = self.session_dir / "optuna_params" / f"{balancer_name.replace(' ', '_')}_params.json"
        with open(json_path, 'w') as f:
            json.dump(optuna_data, f, indent=2)

        print(f"💾 Optuna parametreleri kaydedildi: {json_path}")

    def save_classifier_results(self, classifier_name, results_dict):
        """Sınıflandırıcı sonuçlarını kaydet"""
        classifier_dir = self.session_dir / classifier_name.lower()

        # CSV kaydet
        if 'dataframe' in results_dict:
            csv_path = classifier_dir / f"{classifier_name}_results.csv"
            results_dict['dataframe'].to_csv(csv_path, index=False)

        # JSON özet
        summary_path = classifier_dir / f"{classifier_name}_summary.json"
        summary = {
            'classifier': classifier_name,
            'best_accuracy': results_dict.get('best_accuracy', 0),
            'total_experiments': results_dict.get('total_experiments', 0),
            'timestamp': self.timestamp
        }

        with open(summary_path, 'w') as f:
            json.dump(summary, f, indent=2)

        print(f"📊 {classifier_name} sonuçları kaydedildi")

    def create_classifier_comprehensive_analysis(self, analyzer_results):
        """Her sınıflandırıcı için kapsamlı analiz oluştur - CORE METHOD"""

        if not hasattr(analyzer_results, 'experiment_summary') or not analyzer_results.experiment_summary:
            print("❌ No experiment data available for classifier analysis")
            return

        print("\n🔬 Creating comprehensive classifier-specific analysis...")
        print("   📊 Generating detailed CSV files...")
        print("   🔧 Extracting Optuna parameters...")
        print("   📈 Creating statistical PNG analyses...")
        print("   📋 Building performance reports...")

        # Her model için veri topla ve analiz et
        classifier_data = self._extract_classifier_data(analyzer_results)

        created_analyses = 0
        for classifier_name, data in classifier_data.items():
            if data['experiments']:  # Veri varsa
                print(f"\n📊 Processing {classifier_name.upper()}...")
                self._create_single_classifier_comprehensive_analysis(classifier_name, data)
                created_analyses += 1

        print(f"\n✅ Comprehensive analysis completed for {created_analyses} classifiers")

        # Sınıflandırıcılar arası karşılaştırma
        if created_analyses > 1:
            self._create_classifier_comparison_analysis(classifier_data)

    def _extract_classifier_data(self, analyzer_results):
        """Her sınıflandırıcı için veri çıkar ve organize et"""

        classifier_data = {}

        for result in analyzer_results.experiment_summary:
            if 'all_model_results' in result:
                for model_name, model_metrics in result['all_model_results'].items():

                    # Model verisini initialize et
                    if model_name not in classifier_data:
                        classifier_data[model_name] = {
                            'experiments': [],
                            'optuna_params': [],
                            'performance_summary': {},
                            'best_combinations': []
                        }

                    # Experiment verisi
                    experiment = {
                        'dataset_name': result['dataset_name'],
                        'balancer_name': result['balancer_name'],
                        'num_trials': result.get('num_trials', 1),
                        'execution_time': result.get('execution_time_mean', 0),
                        'is_best_overall': (model_name == result.get('best_model', '')),

                        # Performans metrikleri - mevcut yapıyla uyumlu
                        'accuracy_mean': model_metrics.get('accuracy_mean', 0),
                        'accuracy_std': model_metrics.get('accuracy_std', 0),
                        'precision_mean': model_metrics.get('precision_mean', 0),
                        'precision_std': model_metrics.get('precision_std', 0),
                        'recall_mean': model_metrics.get('recall_mean', 0),
                        'recall_std': model_metrics.get('recall_std', 0),
                        'f1_score_mean': model_metrics.get('f1_score_mean', 0),
                        'f1_score_std': model_metrics.get('f1_score_std', 0),
                        'auc_mean': model_metrics.get('auc_mean', 0),
                        'auc_std': model_metrics.get('auc_std', 0),
                        'balanced_accuracy_mean': model_metrics.get('balanced_accuracy_mean', 0),
                        'balanced_accuracy_std': model_metrics.get('balanced_accuracy_std', 0),
                        'training_time_mean': model_metrics.get('training_time_mean', 0),
                        'training_time_std': model_metrics.get('training_time_std', 0),
                    }

                    classifier_data[model_name]['experiments'].append(experiment)

                    # Optuna parametreleri (varsa)
                    if 'best_params' in result:
                        optuna_entry = {
                            'dataset': result['dataset_name'],
                            'balancer': result['balancer_name'],
                            'best_params': result['best_params'].get(model_name, {}),
                            'best_score': model_metrics.get('f1_score_mean', 0),
                            'trial_count': result.get('num_trials', 1)
                        }
                        classifier_data[model_name]['optuna_params'].append(optuna_entry)

        return classifier_data

    def _create_single_classifier_comprehensive_analysis(self, classifier_name, data):
        """Tek sınıflandırıcı için kapsamlı analiz - CORE ANALYSIS"""

        # Klasör oluştur - mevcut create_directory_structure() ile uyumlu
        classifier_dir = self.session_dir / classifier_name.lower()
        analysis_dir = classifier_dir / "comprehensive_analysis"
        analysis_dir.mkdir(parents=True, exist_ok=True)

        print(f"  📁 Created analysis directory: {analysis_dir}")

        # 1. CSV dosyası oluştur
        df = self._create_classifier_detailed_csv(classifier_name, data, classifier_dir)

        # 2. Optuna parametreleri kaydet
        self._save_classifier_optuna_params(classifier_name, data, classifier_dir)

        # 3. İstatistiksel analiz PNG'leri oluştur (6 adet)
        self._create_classifier_statistical_pngs(classifier_name, data, analysis_dir)

        # 4. Performans özet raporu
        self._create_classifier_performance_report(classifier_name, data, classifier_dir)

        print(f"  ✅ Comprehensive analysis completed for {classifier_name}")

    def _create_classifier_detailed_csv(self, classifier_name, data, classifier_dir):
        """Detaylı CSV dosyası oluştur - mevcut save metodları ile uyumlu"""

        experiments = data['experiments']
        if not experiments:
            print(f"  ⚠️ No experiments found for {classifier_name}")
            return pd.DataFrame()

        # CSV için DataFrame oluştur
        csv_data = []
        for exp in experiments:
            row = {
                'Dataset': exp['dataset_name'],
                'Balancer': exp['balancer_name'],
                'Num_Trials': exp['num_trials'],
                'Is_Best_Overall': exp['is_best_overall'],
                'Execution_Time_Sec': exp['execution_time'],

                # Performans metrikleri
                'Accuracy_Mean': exp['accuracy_mean'],
                'Accuracy_Std': exp['accuracy_std'],
                'Precision_Mean': exp['precision_mean'],
                'Precision_Std': exp['precision_std'],
                'Recall_Mean': exp['recall_mean'],
                'Recall_Std': exp['recall_std'],
                'F1_Score_Mean': exp['f1_score_mean'],
                'F1_Score_Std': exp['f1_score_std'],
                'AUC_Mean': exp['auc_mean'],
                'AUC_Std': exp['auc_std'],
                'Balanced_Accuracy_Mean': exp['balanced_accuracy_mean'],
                'Balanced_Accuracy_Std': exp['balanced_accuracy_std'],
                'Training_Time_Mean': exp['training_time_mean'],
                'Training_Time_Std': exp['training_time_std'],

                # Hesaplanan metrikler
                'F1_CV': exp['f1_score_std'] / exp['f1_score_mean'] if exp['f1_score_mean'] > 0 else 0,
                'Accuracy_CV': exp['accuracy_std'] / exp['accuracy_mean'] if exp['accuracy_mean'] > 0 else 0,
                'Timestamp': datetime.now().strftime('%Y-%m-%d %H:%M:%S')
            }
            csv_data.append(row)

        df = pd.DataFrame(csv_data)

        # CSV kaydet - mevcut klasör yapısı ile uyumlu
        csv_path = classifier_dir / f"{classifier_name}_comprehensive_results.csv"
        df.to_csv(csv_path, index=False, float_format='%.6f')

        print(f"  📄 Comprehensive CSV saved: {csv_path}")
        print(f"      • {len(df)} experiments recorded")
        print(f"      • {df['Dataset'].nunique()} unique datasets")
        print(f"      • {df['Balancer'].nunique()} unique balancers")

        return df

    def _save_classifier_optuna_params(self, classifier_name, data, classifier_dir):
        """Optuna parametrelerini kaydet - mevcut optuna_params klasörü ile uyumlu"""

        optuna_params = data['optuna_params']
        if not optuna_params:
            print(f"  ⚠️ No Optuna parameters found for {classifier_name}")
            return

        # JSON formatında kaydet
        optuna_path = classifier_dir / f"{classifier_name}_optuna_parameters.json"

        optuna_summary = {
            'classifier': classifier_name,
            'total_combinations': len(optuna_params),
            'parameter_details': optuna_params,
            'best_overall': max(optuna_params, key=lambda x: x['best_score']) if optuna_params else None,
            'analysis_timestamp': datetime.now().strftime('%Y-%m-%d %H:%M:%S'),
            'session_id': str(self.session_dir.name)
        }

        with open(optuna_path, 'w', encoding='utf-8') as f:
            json.dump(optuna_summary, f, indent=2, ensure_ascii=False)

        print(f"  🔧 Optuna params JSON saved: {optuna_path}")

        # CSV formatında da kaydet - daha kolay analiz için
        if optuna_params:
            optuna_csv_data = []
            for param_entry in optuna_params:
                row = {
                    'Dataset': param_entry['dataset'],
                    'Balancer': param_entry['balancer'],
                    'Best_Score': param_entry['best_score'],
                    'Trial_Count': param_entry['trial_count']
                }

                # Parametreleri ayrı sütunlar olarak ekle
                best_params = param_entry['best_params']
                for param_name, param_value in best_params.items():
                    row[f'Param_{param_name}'] = param_value

                optuna_csv_data.append(row)

            optuna_df = pd.DataFrame(optuna_csv_data)
            optuna_csv_path = classifier_dir / f"{classifier_name}_optuna_parameters.csv"
            optuna_df.to_csv(optuna_csv_path, index=False)

            print(f"  🔧 Optuna params CSV saved: {optuna_csv_path}")
            print(f"      • {len(optuna_params)} optimization combinations")

            if optuna_summary['best_overall']:
                best = optuna_summary['best_overall']
                print(f"      • Best score: {best['best_score']:.4f}")
                print(f"      • Best combo: {best['dataset']} + {best['balancer']}")

    def _create_classifier_statistical_pngs(self, classifier_name, data, analysis_dir):
        """İstatistiksel analiz PNG'leri oluştur - 6 adet PNG"""

        experiments = data['experiments']
        if not experiments:
            print(f"  ⚠️ No experiments for PNG generation: {classifier_name}")
            return

        df = pd.DataFrame(experiments)

        # Model rengi - mevcut classifier_colors ile uyumlu
        model_color = getattr(self, 'classifier_colors', {
            'svm': '#FF6B6B', 'logistic': '#4ECDC4', 'knn': '#45B7D1',
            'random_forest': '#96CEB4', 'decision_tree': '#FFEAA7'
        }).get(classifier_name, '#333333')

        print(f"  🎨 Creating 6 PNG visualizations for {classifier_name}...")

        # 1. Performans Metrikleri Dağılımı
        self._create_performance_distribution_png(classifier_name, df, analysis_dir, model_color)

        # 2. Dataset Performans Analizi
        self._create_dataset_performance_png(classifier_name, df, analysis_dir, model_color)

        # 3. Balancer Performans Analizi
        self._create_balancer_performance_png(classifier_name, df, analysis_dir, model_color)

        # 4. İstatistiksel Karşılaştırmalar
        self._create_statistical_comparison_png(classifier_name, df, analysis_dir, model_color)

        # 5. Performans Tutarlılığı Analizi
        self._create_consistency_analysis_png(classifier_name, df, analysis_dir, model_color)

        # 6. Zaman Analizi
        self._create_time_analysis_png(classifier_name, df, analysis_dir, model_color)

        print(f"  ✅ 6 PNG visualizations created for {classifier_name}")

    def _create_performance_distribution_png(self, classifier_name, df, analysis_dir, model_color):
        """1. Performans metrikleri dağılımı PNG"""

        fig, axes = plt.subplots(2, 3, figsize=(18, 12))

        metrics = [
            ('accuracy_mean', 'Accuracy'),
            ('precision_mean', 'Precision'),
            ('recall_mean', 'Recall'),
            ('f1_score_mean', 'F1-Score'),
            ('auc_mean', 'AUC'),
            ('balanced_accuracy_mean', 'Balanced Accuracy')
        ]

        for idx, (metric_col, metric_name) in enumerate(metrics):
            row, col = idx // 3, idx % 3
            ax = axes[row, col]

            if metric_col in df.columns:
                metric_data = df[metric_col].dropna()

                if len(metric_data) > 0:
                    # Histogram
                    ax.hist(metric_data, bins=min(15, len(metric_data)), alpha=0.7,
                            color=model_color, edgecolor='black')

                    # İstatistikler ekle
                    mean_val = metric_data.mean()
                    std_val = metric_data.std()

                    ax.axvline(mean_val, color='red', linestyle='--', linewidth=2,
                               label=f'Mean: {mean_val:.3f}')

                    if std_val > 0:
                        ax.axvline(mean_val + std_val, color='orange', linestyle=':', alpha=0.7,
                                   label=f'+1σ: {mean_val + std_val:.3f}')
                        ax.axvline(mean_val - std_val, color='orange', linestyle=':', alpha=0.7,
                                   label=f'-1σ: {mean_val - std_val:.3f}')

                    ax.set_title(f'{metric_name} Distribution', fontweight='bold')
                    ax.set_xlabel(metric_name)
                    ax.set_ylabel('Frequency')
                    ax.legend(fontsize=8)
                    ax.grid(True, alpha=0.3)
                else:
                    ax.text(0.5, 0.5, f'No {metric_name} data',
                            ha='center', va='center', transform=ax.transAxes)
                    ax.set_title(f'{metric_name} Distribution', fontweight='bold')

        plt.suptitle(f'{classifier_name.upper()} - PERFORMANCE METRICS DISTRIBUTION',
                     fontsize=16, fontweight='bold')
        plt.tight_layout()
        plt.savefig(analysis_dir / f"{classifier_name}_01_performance_distribution.png",
                    dpi=300, bbox_inches='tight')
        plt.close()

    def _create_dataset_performance_png(self, classifier_name, df, analysis_dir, model_color):
        """2. Dataset performans analizi PNG"""

        fig, axes = plt.subplots(2, 2, figsize=(16, 12))

        # 1. Dataset'e göre ortalama performans
        ax1 = axes[0, 0]
        if 'dataset_name' in df.columns and 'f1_score_mean' in df.columns:
            dataset_perf = df.groupby('dataset_name')['f1_score_mean'].agg(['mean', 'std', 'count'])
            dataset_perf = dataset_perf.sort_values('mean', ascending=False)

            if not dataset_perf.empty:
                bars = ax1.bar(range(len(dataset_perf)), dataset_perf['mean'],
                               yerr=dataset_perf['std'], capsize=5,
                               color=model_color, alpha=0.7)
                ax1.set_xticks(range(len(dataset_perf)))
                ax1.set_xticklabels(dataset_perf.index, rotation=45)
                ax1.set_title(f'{classifier_name.upper()} - F1-Score by Dataset')
                ax1.set_ylabel('F1-Score')
                ax1.grid(True, alpha=0.3)

                # Değerleri ekle
                for bar, mean_val in zip(bars, dataset_perf['mean']):
                    ax1.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.01,
                             f'{mean_val:.3f}', ha='center', va='bottom', fontweight='bold', fontsize=8)

        # 2. Dataset zorluk sıralaması
        ax2 = axes[0, 1]
        if 'dataset_name' in df.columns:
            metrics = ['accuracy_mean', 'precision_mean', 'recall_mean', 'f1_score_mean']
            available_metrics = [m for m in metrics if m in df.columns and df[m].notna().any()]

            if available_metrics:
                dataset_avg = df.groupby('dataset_name')[available_metrics].mean()
                dataset_difficulty = dataset_avg.mean(axis=1).sort_values()

                colors_diff = ['red' if score < 0.7 else 'orange' if score < 0.8 else 'green'
                               for score in dataset_difficulty.values]

                dataset_difficulty.plot(kind='barh', ax=ax2, color=colors_diff, alpha=0.7)
                ax2.set_title(f'{classifier_name.upper()} - Dataset Difficulty Ranking')
                ax2.set_xlabel('Average Performance Score')
                ax2.grid(True, alpha=0.3)

        # 3. Dataset performans heatmap
        ax3 = axes[1, 0]
        if all(col in df.columns for col in ['dataset_name', 'balancer_name', 'f1_score_mean']):
            try:
                heatmap_data = df.pivot_table(values='f1_score_mean',
                                              index='dataset_name',
                                              columns='balancer_name',
                                              aggfunc='mean')

                if not heatmap_data.empty:
                    sns.heatmap(heatmap_data, annot=True, fmt='.3f', cmap='RdYlGn',
                                ax=ax3, cbar_kws={'label': 'F1-Score'})
                    ax3.set_title(f'{classifier_name.upper()} - Dataset vs Balancer Performance')
            except Exception as e:
                ax3.text(0.5, 0.5, f'Heatmap generation failed\n{str(e)[:30]}...',
                         ha='center', va='center', transform=ax3.transAxes)
                ax3.set_title(f'{classifier_name.upper()} - Dataset vs Balancer Performance')

        # 4. En iyi dataset-balancer kombinasyonları
        ax4 = axes[1, 1]
        if all(col in df.columns for col in ['dataset_name', 'balancer_name', 'f1_score_mean']):
            top_10 = df.nlargest(min(10, len(df)), 'f1_score_mean')

            if not top_10.empty:
                combo_labels = [f"{row['dataset_name'][:8]}\n+{row['balancer_name'][:8]}"
                                for _, row in top_10.iterrows()]

                y_pos = range(len(top_10))
                ax4.barh(y_pos, top_10['f1_score_mean'], color=model_color, alpha=0.8)
                ax4.set_yticks(y_pos)
                ax4.set_yticklabels(combo_labels, fontsize=8)
                ax4.set_xlabel('F1-Score')
                ax4.set_title(f'{classifier_name.upper()} - Top {len(top_10)} Combinations')
                ax4.grid(True, alpha=0.3)

        plt.suptitle(f'{classifier_name.upper()} - DATASET PERFORMANCE ANALYSIS',
                     fontsize=16, fontweight='bold')
        plt.tight_layout()
        plt.savefig(analysis_dir / f"{classifier_name}_02_dataset_analysis.png",
                    dpi=300, bbox_inches='tight')
        plt.close()

    def _create_balancer_performance_png(self, classifier_name, df, analysis_dir, model_color):
        """3. Balancer performans analizi PNG"""

        fig, axes = plt.subplots(2, 2, figsize=(16, 12))

        # 1. Balancer performans sıralaması
        ax1 = axes[0, 0]
        if 'balancer_name' in df.columns and 'f1_score_mean' in df.columns:
            balancer_perf = df.groupby('balancer_name')['f1_score_mean'].agg(['mean', 'std', 'count'])
            balancer_perf = balancer_perf.sort_values('mean', ascending=False)

            if not balancer_perf.empty:
                balancer_perf['mean'].plot(kind='bar', ax=ax1, color=model_color, alpha=0.7,
                                           yerr=balancer_perf['std'], capsize=5)
                ax1.set_title(f'{classifier_name.upper()} - Performance by Balancer')
                ax1.set_ylabel('F1-Score')
                ax1.tick_params(axis='x', rotation=45)
                ax1.grid(True, alpha=0.3)

        # 2. Balancer tutarlılığı
        ax2 = axes[0, 1]
        if 'balancer_name' in df.columns and 'f1_score_mean' in df.columns:
            balancer_consistency = df.groupby('balancer_name')['f1_score_mean'].std().sort_values()

            if not balancer_consistency.empty:
                colors_consistency = plt.cm.RdYlGn_r(np.linspace(0.2, 0.8, len(balancer_consistency)))
                balancer_consistency.plot(kind='bar', ax=ax2, color=colors_consistency, alpha=0.7)
                ax2.set_title(f'{classifier_name.upper()} - Balancer Consistency\n(Lower = More Consistent)')
                ax2.set_ylabel('F1-Score Std Dev')
                ax2.tick_params(axis='x', rotation=45)
                ax2.grid(True, alpha=0.3)

        # 3. Balancer kazanma oranları
        ax3 = axes[1, 0]
        if 'balancer_name' in df.columns and 'is_best_overall' in df.columns:
            # Her balancer için best olan durumları say
            balancer_wins = df[df['is_best_overall'] == True]['balancer_name'].value_counts()

            if not balancer_wins.empty:
                balancer_wins.plot(kind='pie', ax=ax3, autopct='%1.1f%%',
                                   colors=plt.cm.Set3.colors)
                ax3.set_title(f'{classifier_name.upper()} - Balancer Win Distribution')
                ax3.set_ylabel('')
            else:
                ax3.text(0.5, 0.5, 'No wins recorded',
                         ha='center', va='center', transform=ax3.transAxes)
                ax3.set_title(f'{classifier_name.upper()} - Balancer Win Distribution')

        # 4. Balancer etkisi (mean vs std scatter)
        ax4 = axes[1, 1]
        if 'balancer_name' in df.columns and 'f1_score_mean' in df.columns:
            balancer_stats = df.groupby('balancer_name')['f1_score_mean'].agg(['mean', 'std'])
            balancer_stats = balancer_stats.dropna()

            if not balancer_stats.empty:
                scatter = ax4.scatter(balancer_stats['std'], balancer_stats['mean'],
                                      s=100, alpha=0.7, color=model_color, edgecolors='black')

                # Balancer isimlerini ekle
                for i, (balancer_name, row) in enumerate(balancer_stats.iterrows()):
                    ax4.annotate(balancer_name[:6], (row['std'], row['mean']),
                                 xytext=(5, 5), textcoords='offset points', fontsize=8)

                ax4.set_xlabel('F1-Score Std Dev (Consistency)')
                ax4.set_ylabel('F1-Score Mean (Performance)')
                ax4.set_title(f'{classifier_name.upper()} - Performance vs Consistency\n(Top-left = Best)')
                ax4.grid(True, alpha=0.3)

                # İdeal bölgeyi işaretle
                ax4.axhline(y=0.8, color='green', linestyle='--', alpha=0.5, label='Good Performance')
                ax4.axvline(x=0.05, color='green', linestyle='--', alpha=0.5, label='Good Consistency')
                ax4.legend(fontsize=8)

        plt.suptitle(f'{classifier_name.upper()} - BALANCER ANALYSIS',
                     fontsize=16, fontweight='bold')
        plt.tight_layout()
        plt.savefig(analysis_dir / f"{classifier_name}_03_balancer_analysis.png",
                    dpi=300, bbox_inches='tight')
        plt.close()

    def _create_statistical_comparison_png(self, classifier_name, df, analysis_dir, model_color):
        """4. İstatistiksel karşılaştırmalar PNG"""

        fig, axes = plt.subplots(2, 2, figsize=(16, 12))

        # 1. Metrics correlation heatmap
        ax1 = axes[0, 0]
        metrics_cols = ['accuracy_mean', 'precision_mean', 'recall_mean', 'f1_score_mean', 'auc_mean']
        available_metrics = [col for col in metrics_cols if col in df.columns and df[col].notna().any()]

        if len(available_metrics) >= 2:
            corr_matrix = df[available_metrics].corr()
            sns.heatmap(corr_matrix, annot=True, fmt='.3f', cmap='RdBu_r',
                        center=0, ax=ax1, square=True)
            ax1.set_title(f'{classifier_name.upper()} - Metrics Correlation')
        else:
            ax1.text(0.5, 0.5, 'Insufficient data\nfor correlation',
                     ha='center', va='center', transform=ax1.transAxes)
            ax1.set_title(f'{classifier_name.upper()} - Metrics Correlation')

        # 2. Performance vs Variability
        ax2 = axes[0, 1]
        if all(col in df.columns for col in ['f1_score_mean', 'f1_score_std']):
            valid_data = df.dropna(subset=['f1_score_mean', 'f1_score_std'])
            if not valid_data.empty:
                scatter = ax2.scatter(valid_data['f1_score_std'], valid_data['f1_score_mean'],
                                      alpha=0.7, s=100, color=model_color, edgecolors='black')
                ax2.set_xlabel('F1-Score Std Dev')
                ax2.set_ylabel('F1-Score Mean')
                ax2.set_title(f'{classifier_name.upper()} - Performance vs Variability')
                ax2.grid(True, alpha=0.3)

                # Trend line ekle
                if len(valid_data) > 2:
                    z = np.polyfit(valid_data['f1_score_std'], valid_data['f1_score_mean'], 1)
                    p = np.poly1d(z)
                    ax2.plot(valid_data['f1_score_std'], p(valid_data['f1_score_std']), "--",
                             alpha=0.8, color='red',
                             label=f'Trend (R²={np.corrcoef(valid_data["f1_score_std"], valid_data["f1_score_mean"])[0, 1] ** 2:.3f})')
                    ax2.legend()

        # 3. Training time distribution
        ax3 = axes[1, 0]
        if 'training_time_mean' in df.columns:
            time_data = df['training_time_mean'].dropna()
            if not time_data.empty and len(time_data) > 0:
                ax3.hist(time_data, bins=min(12, len(time_data)), alpha=0.7,
                         color=model_color, edgecolor='black')
                ax3.axvline(time_data.mean(), color='red', linestyle='--',
                            label=f'Mean: {time_data.mean():.2f}s')
                ax3.axvline(time_data.median(), color='orange', linestyle='-',
                            label=f'Median: {time_data.median():.2f}s')
                ax3.set_xlabel('Training Time (seconds)')
                ax3.set_ylabel('Frequency')
                ax3.set_title(f'{classifier_name.upper()} - Training Time Distribution')
                ax3.legend()
                ax3.grid(True, alpha=0.3)
            else:
                ax3.text(0.5, 0.5, 'No training time data',
                         ha='center', va='center', transform=ax3.transAxes)
                ax3.set_title(f'{classifier_name.upper()} - Training Time Distribution')

        # 4. Outlier analysis
        ax4 = axes[1, 1]
        if 'f1_score_mean' in df.columns and len(df) > 4:
            # F1-Score için boxplot
            f1_data = df['f1_score_mean'].dropna()
            if not f1_data.empty:
                box_data = [f1_data.values]
                bp = ax4.boxplot(box_data, labels=['F1-Score'], patch_artist=True)
                bp['boxes'][0].set_facecolor(model_color)
                bp['boxes'][0].set_alpha(0.7)

                # Outlier'ları identify et
                Q1 = f1_data.quantile(0.25)
                Q3 = f1_data.quantile(0.75)
                IQR = Q3 - Q1
                outliers = df[(df['f1_score_mean'] < Q1 - 1.5 * IQR) |
                              (df['f1_score_mean'] > Q3 + 1.5 * IQR)]

                ax4.set_title(f'{classifier_name.upper()} - F1-Score Distribution\n({len(outliers)} outliers detected)')
                ax4.grid(True, alpha=0.3)

                # Outlier bilgilerini ekle
                if not outliers.empty:
                    outlier_text = f"Outliers:\n"
                    for _, row in outliers.head(3).iterrows():  # En fazla 3 outlier göster
                        outlier_text += f"• {row['dataset_name'][:8]}+{row['balancer_name'][:6]}: {row['f1_score_mean']:.3f}\n"
                    ax4.text(0.02, 0.98, outlier_text, transform=ax4.transAxes,
                             verticalalignment='top', fontsize=8,
                             bbox=dict(boxstyle='round,pad=0.3', facecolor='yellow', alpha=0.3))
        else:
            ax4.text(0.5, 0.5, 'Insufficient data\nfor outlier analysis',
                     ha='center', va='center', transform=ax4.transAxes)
            ax4.set_title(f'{classifier_name.upper()} - F1-Score Distribution')

        plt.suptitle(f'{classifier_name.upper()} - STATISTICAL ANALYSIS',
                     fontsize=16, fontweight='bold')
        plt.tight_layout()
        plt.savefig(analysis_dir / f"{classifier_name}_04_statistical_analysis.png",
                    dpi=300, bbox_inches='tight')
        plt.close()

    def _create_consistency_analysis_png(self, classifier_name, df, analysis_dir, model_color):
        """5. Performans tutarlılığı analizi PNG"""

        fig, axes = plt.subplots(2, 2, figsize=(16, 12))

        # 1. CV (Coefficient of Variation) analysis
        ax1 = axes[0, 0]
        metrics = ['accuracy', 'precision', 'recall', 'f1_score', 'auc']
        cv_data = []
        cv_labels = []

        for metric in metrics:
            mean_col = f'{metric}_mean'
            std_col = f'{metric}_std'
            if mean_col in df.columns and std_col in df.columns:
                valid_data = df[[mean_col, std_col]].dropna()
                if not valid_data.empty and (valid_data[mean_col] > 0).any():
                    cv_values = valid_data[std_col] / valid_data[mean_col]
                    cv_data.append(cv_values.values)
                    cv_labels.append(metric.title())

        if cv_data:
            bp = ax1.boxplot(cv_data, labels=cv_labels, patch_artist=True)
            for box in bp['boxes']:
                box.set_facecolor(model_color)
                box.set_alpha(0.7)

            ax1.set_title(f'{classifier_name.upper()} - Coefficient of Variation\n(Lower = More Consistent)')
            ax1.set_ylabel('CV (Std/Mean)')
            ax1.grid(True, alpha=0.3)
            ax1.tick_params(axis='x', rotation=45)
        else:
            ax1.text(0.5, 0.5, 'No CV data available',
                     ha='center', va='center', transform=ax1.transAxes)
            ax1.set_title(f'{classifier_name.upper()} - Coefficient of Variation')

        # 2. Consistency by dataset
        ax2 = axes[0, 1]
        if all(col in df.columns for col in ['dataset_name', 'f1_score_mean', 'f1_score_std']):
            dataset_consistency = df.groupby('dataset_name').agg({
                'f1_score_mean': 'mean',
                'f1_score_std': 'mean'
            }).dropna()

            if not dataset_consistency.empty and (dataset_consistency['f1_score_mean'] > 0).all():
                dataset_consistency['cv'] = dataset_consistency['f1_score_std'] / dataset_consistency['f1_score_mean']
                dataset_consistency = dataset_consistency.sort_values('cv')

                bars = ax2.bar(range(len(dataset_consistency)), dataset_consistency['cv'],
                               color=model_color, alpha=0.7)
                ax2.set_xticks(range(len(dataset_consistency)))
                ax2.set_xticklabels(dataset_consistency.index, rotation=45)
                ax2.set_title(f'{classifier_name.upper()} - Consistency by Dataset')
                ax2.set_ylabel('Coefficient of Variation')
                ax2.grid(True, alpha=0.3)

                # Threshold line
                ax2.axhline(y=0.1, color='red', linestyle='--', alpha=0.7, label='High Variability (>0.1)')
                ax2.legend()

        # 3. Consistency by balancer
        ax3 = axes[1, 0]
        if all(col in df.columns for col in ['balancer_name', 'f1_score_mean', 'f1_score_std']):
            balancer_consistency = df.groupby('balancer_name').agg({
                'f1_score_mean': 'mean',
                'f1_score_std': 'mean'
            }).dropna()

            if not balancer_consistency.empty and (balancer_consistency['f1_score_mean'] > 0).all():
                balancer_consistency['cv'] = balancer_consistency['f1_score_std'] / balancer_consistency[
                    'f1_score_mean']
                balancer_consistency = balancer_consistency.sort_values('cv')

                balancer_consistency['cv'].plot(kind='barh', ax=ax3, color=model_color, alpha=0.7)
                ax3.set_title(f'{classifier_name.upper()} - Consistency by Balancer')
                ax3.set_xlabel('Coefficient of Variation')
                ax3.grid(True, alpha=0.3)

        # 4. Stability over experiments
        ax4 = axes[1, 1]
        if 'f1_score_mean' in df.columns and len(df) > 1:
            # Experiment order ile performance trend
            experiment_order = range(len(df))
            f1_scores = df['f1_score_mean'].values

            ax4.plot(experiment_order, f1_scores, marker='o',
                     linewidth=2, markersize=6, color=model_color, alpha=0.7)

            if 'f1_score_std' in df.columns:
                f1_stds = df['f1_score_std'].values
                ax4.fill_between(experiment_order,
                                 f1_scores - f1_stds,
                                 f1_scores + f1_stds,
                                 alpha=0.3, color=model_color)

            ax4.set_xlabel('Experiment Order')
            ax4.set_ylabel('F1-Score')
            ax4.set_title(f'{classifier_name.upper()} - Performance Stability Over Experiments')
            ax4.grid(True, alpha=0.3)

            # Trend line
            if len(df) > 3:
                z = np.polyfit(experiment_order, f1_scores, 1)
                p = np.poly1d(z)
                ax4.plot(experiment_order, p(experiment_order), "--", alpha=0.8, color='red')

                # Trend direction
                slope = z[0]
                if slope > 0.001:
                    trend_text = "↗ Improving"
                    trend_color = 'lightgreen'
                elif slope < -0.001:
                    trend_text = "↘ Declining"
                    trend_color = 'lightcoral'
                else:
                    trend_text = "→ Stable"
                    trend_color = 'lightblue'

                ax4.text(0.02, 0.98, trend_text, transform=ax4.transAxes,
                         verticalalignment='top', fontweight='bold',
                         bbox=dict(boxstyle='round,pad=0.3', facecolor=trend_color, alpha=0.7))

        plt.suptitle(f'{classifier_name.upper()} - CONSISTENCY ANALYSIS',
                     fontsize=16, fontweight='bold')
        plt.tight_layout()
        plt.savefig(analysis_dir / f"{classifier_name}_05_consistency_analysis.png",
                    dpi=300, bbox_inches='tight')
        plt.close()

    def _create_time_analysis_png(self, classifier_name, df, analysis_dir, model_color):
        """6. Zaman analizi PNG"""

        fig, axes = plt.subplots(2, 2, figsize=(16, 12))

        # 1. Training time vs Performance
        ax1 = axes[0, 0]
        if all(col in df.columns for col in ['training_time_mean', 'f1_score_mean']):
            valid_data = df.dropna(subset=['training_time_mean', 'f1_score_mean'])
            if not valid_data.empty:
                # Efficiency hesapla (Performance per unit time)
                efficiency = valid_data['f1_score_mean'] / (valid_data['training_time_mean'] + 0.01)

                scatter = ax1.scatter(valid_data['training_time_mean'], valid_data['f1_score_mean'],
                                      c=efficiency, cmap='viridis', alpha=0.7, s=100, edgecolors='black')
                ax1.set_xlabel('Training Time (seconds)')
                ax1.set_ylabel('F1-Score')
                ax1.set_title(f'{classifier_name.upper()} - Performance vs Training Time\n(Color: Efficiency)')
                plt.colorbar(scatter, ax=ax1, label='Efficiency (F1/Time)')
                ax1.grid(True, alpha=0.3)

        # 2. Training time by dataset
        ax2 = axes[0, 1]
        if all(col in df.columns for col in ['dataset_name', 'training_time_mean']):
            time_by_dataset = df.groupby('dataset_name')['training_time_mean'].agg(['mean', 'std'])
            time_by_dataset = time_by_dataset.dropna()

            if not time_by_dataset.empty:
                time_by_dataset['mean'].plot(kind='bar', ax=ax2, color=model_color, alpha=0.7,
                                             yerr=time_by_dataset['std'], capsize=5)
                ax2.set_title(f'{classifier_name.upper()} - Training Time by Dataset')
                ax2.set_ylabel('Training Time (seconds)')
                ax2.tick_params(axis='x', rotation=45)
                ax2.grid(True, alpha=0.3)

        # 3. Training time by balancer
        ax3 = axes[1, 0]
        if all(col in df.columns for col in ['balancer_name', 'training_time_mean']):
            time_by_balancer = df.groupby('balancer_name')['training_time_mean'].mean().sort_values()
            time_by_balancer = time_by_balancer.dropna()

            if not time_by_balancer.empty:
                time_by_balancer.plot(kind='barh', ax=ax3, color=model_color, alpha=0.7)
                ax3.set_title(f'{classifier_name.upper()} - Training Time by Balancer')
                ax3.set_xlabel('Training Time (seconds)')
                ax3.grid(True, alpha=0.3)

        # 4. Execution time analysis
        ax4 = axes[1, 1]
        if 'execution_time' in df.columns:
            exec_time_data = df['execution_time'].dropna()
            if not exec_time_data.empty and len(exec_time_data) > 0:
                # Histogram + statistics
                ax4.hist(exec_time_data, bins=min(12, len(exec_time_data)),
                         alpha=0.7, color=model_color, edgecolor='black')

                # İstatistikler
                mean_time = exec_time_data.mean()
                median_time = exec_time_data.median()

                ax4.axvline(mean_time, color='red', linestyle='--', linewidth=2,
                            label=f'Mean: {mean_time:.2f}s')
                ax4.axvline(median_time, color='orange', linestyle='-', linewidth=2,
                            label=f'Median: {median_time:.2f}s')

                ax4.set_xlabel('Total Execution Time (seconds)')
                ax4.set_ylabel('Frequency')
                ax4.set_title(f'{classifier_name.upper()} - Total Execution Time Distribution')
                ax4.legend()
                ax4.grid(True, alpha=0.3)

                # Time classification
                if mean_time < 5:
                    time_class = "⚡ Very Fast"
                    time_color = 'lightgreen'
                elif mean_time < 30:
                    time_class = "🚀 Fast"
                    time_color = 'lightblue'
                elif mean_time < 120:
                    time_class = "⏱️ Moderate"
                    time_color = 'yellow'
                else:
                    time_class = "🐌 Slow"
                    time_color = 'lightcoral'

                ax4.text(0.02, 0.98, time_class, transform=ax4.transAxes,
                         verticalalignment='top', fontweight='bold', fontsize=12,
                         bbox=dict(boxstyle='round,pad=0.3', facecolor=time_color, alpha=0.7))

        plt.suptitle(f'{classifier_name.upper()} - TIME ANALYSIS',
                     fontsize=16, fontweight='bold')
        plt.tight_layout()
        plt.savefig(analysis_dir / f"{classifier_name}_06_time_analysis.png",
                    dpi=300, bbox_inches='tight')
        plt.close()

    def _create_classifier_performance_report(self, classifier_name, data, classifier_dir):
        """Performans özet raporu oluştur - TXT formatında"""

        experiments = data['experiments']
        optuna_params = data['optuna_params']

        if not experiments:
            print(f"  ⚠️ No experiments for report generation: {classifier_name}")
            return

        report_path = classifier_dir / f"{classifier_name}_performance_report.txt"

        with open(report_path, 'w', encoding='utf-8') as f:
            f.write(f"{classifier_name.upper()} - COMPREHENSIVE PERFORMANCE REPORT\n")
            f.write("=" * 60 + "\n\n")

            # Genel özet
            f.write("OVERVIEW:\n")
            f.write(f"• Total experiments: {len(experiments)}\n")
            f.write(f"• Datasets tested: {len(set(exp['dataset_name'] for exp in experiments))}\n")
            f.write(f"• Balancers tested: {len(set(exp['balancer_name'] for exp in experiments))}\n")
            f.write(f"• Optuna optimizations: {len(optuna_params)}\n")
            f.write(f"• Report generated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")

            # En iyi performans
            best_exp = max(experiments, key=lambda x: x['f1_score_mean'])
            f.write(f"\nBEST PERFORMANCE:\n")
            f.write(f"• Best F1-Score: {best_exp['f1_score_mean']:.4f} (±{best_exp['f1_score_std']:.4f})\n")
            f.write(f"• Best Accuracy: {best_exp['accuracy_mean']:.4f} (±{best_exp['accuracy_std']:.4f})\n")
            f.write(f"• Best Precision: {best_exp['precision_mean']:.4f} (±{best_exp['precision_std']:.4f})\n")
            f.write(f"• Best Recall: {best_exp['recall_mean']:.4f} (±{best_exp['recall_std']:.4f})\n")
            f.write(f"• Best AUC: {best_exp['auc_mean']:.4f} (±{best_exp['auc_std']:.4f})\n")
            f.write(f"• Dataset: {best_exp['dataset_name']}\n")
            f.write(f"• Balancer: {best_exp['balancer_name']}\n")
            f.write(f"• Training time: {best_exp['training_time_mean']:.2f}s (±{best_exp['training_time_std']:.2f}s)\n")
            f.write(f"• Is best overall: {'YES' if best_exp['is_best_overall'] else 'NO'}\n")

            # Ortalama performans
            avg_f1 = np.mean([exp['f1_score_mean'] for exp in experiments])
            avg_acc = np.mean([exp['accuracy_mean'] for exp in experiments])
            avg_precision = np.mean([exp['precision_mean'] for exp in experiments])
            avg_recall = np.mean([exp['recall_mean'] for exp in experiments])
            avg_auc = np.mean([exp['auc_mean'] for exp in experiments])
            avg_training_time = np.mean([exp['training_time_mean'] for exp in experiments])

            f.write(f"\nAVERAGE PERFORMANCE:\n")
            f.write(f"• Average F1-Score: {avg_f1:.4f}\n")
            f.write(f"• Average Accuracy: {avg_acc:.4f}\n")
            f.write(f"• Average Precision: {avg_precision:.4f}\n")
            f.write(f"• Average Recall: {avg_recall:.4f}\n")
            f.write(f"• Average AUC: {avg_auc:.4f}\n")
            f.write(f"• Average Training Time: {avg_training_time:.2f}s\n")

            # Performance variability
            std_f1 = np.std([exp['f1_score_mean'] for exp in experiments])
            cv_f1 = std_f1 / avg_f1 if avg_f1 > 0 else 0

            f.write(f"\nPERFORMANCE CONSISTENCY:\n")
            f.write(f"• F1-Score Std Dev: {std_f1:.4f}\n")
            f.write(f"• F1-Score CV: {cv_f1:.4f}\n")

            if cv_f1 < 0.05:
                consistency_level = "Excellent (Very Consistent)"
            elif cv_f1 < 0.1:
                consistency_level = "Good (Reasonably Consistent)"
            elif cv_f1 < 0.2:
                consistency_level = "Moderate (Some Variability)"
            else:
                consistency_level = "Poor (High Variability)"

            f.write(f"• Consistency Level: {consistency_level}\n")

            # En iyi dataset/balancer kombinasyonları
            dataset_scores = {}
            balancer_scores = {}

            for exp in experiments:
                dataset = exp['dataset_name']
                balancer = exp['balancer_name']
                score = exp['f1_score_mean']

                if dataset not in dataset_scores:
                    dataset_scores[dataset] = []
                if balancer not in balancer_scores:
                    balancer_scores[balancer] = []

                dataset_scores[dataset].append(score)
                balancer_scores[balancer].append(score)

            # Dataset performansları
            f.write(f"\nDATASET PERFORMANCE RANKING:\n")
            dataset_avg_scores = {k: np.mean(v) for k, v in dataset_scores.items()}
            sorted_datasets = sorted(dataset_avg_scores.items(), key=lambda x: x[1], reverse=True)

            for rank, (dataset, avg_score) in enumerate(sorted_datasets, 1):
                f.write(f"• {rank}. {dataset}: {avg_score:.4f} (avg F1-Score)\n")

            # Balancer performansları
            f.write(f"\nBALANCER PERFORMANCE RANKING:\n")
            balancer_avg_scores = {k: np.mean(v) for k, v in balancer_scores.items()}
            sorted_balancers = sorted(balancer_avg_scores.items(), key=lambda x: x[1], reverse=True)

            for rank, (balancer, avg_score) in enumerate(sorted_balancers, 1):
                f.write(f"• {rank}. {balancer}: {avg_score:.4f} (avg F1-Score)\n")

            # Kazanma istatistikleri
            win_count = sum(1 for exp in experiments if exp['is_best_overall'])
            win_rate = win_count / len(experiments) * 100

            f.write(f"\nCOMPETITIVENESS:\n")
            f.write(f"• Win rate: {win_rate:.1f}% ({win_count}/{len(experiments)})\n")

            if win_rate > 50:
                competitiveness = "Dominant model - consistently outperforms others"
            elif win_rate > 25:
                competitiveness = "Competitive model - frequently among the best"
            elif win_rate > 10:
                competitiveness = "Specialized model - performs well in specific scenarios"
            else:
                competitiveness = "Underperforming model - rarely the best choice"

            f.write(f"• Classification: {competitiveness}\n")

            # Optuna parametreleri analizi
            if optuna_params:
                f.write(f"\nOPTUNA OPTIMIZATION RESULTS:\n")
                best_optuna = max(optuna_params, key=lambda x: x['best_score'])
                f.write(f"• Best optimized score: {best_optuna['best_score']:.4f}\n")
                f.write(f"• Best optimization setup:\n")
                f.write(f"  - Dataset: {best_optuna['dataset']}\n")
                f.write(f"  - Balancer: {best_optuna['balancer']}\n")
                f.write(f"  - Trial count: {best_optuna['trial_count']}\n")
                f.write(f"• Best parameters:\n")
                for param_name, param_value in best_optuna['best_params'].items():
                    f.write(f"  - {param_name}: {param_value}\n")

                # Parametre analizi
                all_params = {}
                for optuna_entry in optuna_params:
                    for param_name, param_value in optuna_entry['best_params'].items():
                        if param_name not in all_params:
                            all_params[param_name] = []
                        all_params[param_name].append(param_value)

                f.write(f"\nPARAMETER ANALYSIS:\n")
                for param_name, param_values in all_params.items():
                    if param_values:
                        if isinstance(param_values[0], (int, float)):
                            f.write(f"• {param_name}:\n")
                            f.write(f"  - Mean: {np.mean(param_values):.4f}\n")
                            f.write(f"  - Std Dev: {np.std(param_values):.4f}\n")
                            f.write(f"  - Range: [{min(param_values):.4f}, {max(param_values):.4f}]\n")
                        else:
                            unique_values = list(set(param_values))
                            f.write(f"• {param_name}: {unique_values}\n")

            # Öneriler
            f.write(f"\nRECOMMENDATIONS:\n")

            if win_rate > 50:
                f.write(f"• {classifier_name.upper()} is a strong choice for this problem domain\n")
            elif win_rate > 25:
                f.write(f"• {classifier_name.upper()} is competitive and worth considering\n")
            else:
                f.write(f"• Consider other models, {classifier_name.upper()} shows limited performance\n")

            if cv_f1 < 0.1:
                f.write(f"• Performance is consistent across different datasets and balancers\n")
            else:
                f.write(f"• Performance varies significantly - careful dataset/balancer selection needed\n")

            # En iyi kombinasyon önerisi
            best_dataset = sorted_datasets[0][0] if sorted_datasets else "N/A"
            best_balancer = sorted_balancers[0][0] if sorted_balancers else "N/A"
            f.write(f"• Recommended combination: {best_dataset} + {best_balancer}\n")

            if avg_training_time < 5:
                f.write(f"• Training is fast - suitable for real-time applications\n")
            elif avg_training_time < 30:
                f.write(f"• Training time is reasonable for most applications\n")
            else:
                f.write(f"• Training is slow - consider optimization or faster alternatives\n")

            f.write(f"\nSESSION INFO:\n")
            f.write(f"• Session directory: {self.session_dir}\n")
            f.write(f"• Timestamp: {self.timestamp}\n")

        print(f"  📋 Performance report saved: {report_path}")

    def _create_classifier_comparison_analysis(self, classifier_data):
        """Sınıflandırıcılar arası karşılaştırma analizi"""

        if len(classifier_data) < 2:
            print("  ⚠️ Not enough classifiers for comparison analysis")
            return

        comparison_dir = self.session_dir / "classifier_comparison"
        comparison_dir.mkdir(parents=True, exist_ok=True)

        print(f"  🔄 Creating classifier comparison analysis...")

        # Karşılaştırma PNG'si oluştur
        self._create_classifier_comparison_png(classifier_data, comparison_dir)

        # Karşılaştırma CSV'si oluştur
        self._create_classifier_comparison_csv(classifier_data, comparison_dir)

        # Karşılaştırma raporu oluştur
        self._create_classifier_comparison_report(classifier_data, comparison_dir)

        print(f"  ✅ Classifier comparison analysis saved to: {comparison_dir}")

    def _create_classifier_comparison_png(self, classifier_data, comparison_dir):
        """Sınıflandırıcı karşılaştırma görselleştirmesi"""

        fig, axes = plt.subplots(2, 2, figsize=(16, 12))

        # Renk paleti - mevcut classifier_colors ile uyumlu
        colors = getattr(self, 'classifier_colors', {
            'svm': '#FF6B6B', 'logistic': '#4ECDC4', 'knn': '#45B7D1',
            'random_forest': '#96CEB4', 'decision_tree': '#FFEAA7'
        })

        # 1. Ortalama performans karşılaştırması
        ax1 = axes[0, 0]
        classifier_names = []
        avg_f1_scores = []
        avg_accuracies = []
        chart_colors = []

        for clf_name, data in classifier_data.items():
            if data['experiments']:
                classifier_names.append(clf_name.upper())
                avg_f1_scores.append(np.mean([exp['f1_score_mean'] for exp in data['experiments']]))
                avg_accuracies.append(np.mean([exp['accuracy_mean'] for exp in data['experiments']]))
                chart_colors.append(colors.get(clf_name, '#333333'))

        x = np.arange(len(classifier_names))
        width = 0.35

        bars1 = ax1.bar(x - width / 2, avg_f1_scores, width, label='F1-Score',
                        color=chart_colors, alpha=0.8)
        bars2 = ax1.bar(x + width / 2, avg_accuracies, width, label='Accuracy',
                        color=chart_colors, alpha=0.5)

        ax1.set_xlabel('Classifiers')
        ax1.set_ylabel('Score')
        ax1.set_title('Average Performance Comparison')
        ax1.set_xticks(x)
        ax1.set_xticklabels(classifier_names)
        ax1.legend()
        ax1.grid(True, alpha=0.3)

        # Değerleri ekle
        for bar, score in zip(bars1, avg_f1_scores):
            ax1.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.01,
                     f'{score:.3f}', ha='center', va='bottom', fontsize=8, fontweight='bold')

        # 2. Win rate karşılaştırması
        ax2 = axes[0, 1]
        win_rates = []
        for clf_name, data in classifier_data.items():
            if data['experiments']:
                win_count = sum(1 for exp in data['experiments'] if exp['is_best_overall'])
                win_rate = win_count / len(data['experiments']) * 100
                win_rates.append(win_rate)

        bars = ax2.bar(classifier_names, win_rates, color=chart_colors, alpha=0.8)
        ax2.set_xlabel('Classifiers')
        ax2.set_ylabel('Win Rate (%)')
        ax2.set_title('Win Rate Comparison')
        ax2.grid(True, alpha=0.3)

        for bar, rate in zip(bars, win_rates):
            ax2.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 1,
                     f'{rate:.1f}%', ha='center', va='bottom', fontweight='bold')

        # 3. Performance distribution karşılaştırması
        ax3 = axes[1, 0]
        f1_data_by_classifier = []
        classifier_labels = []

        for clf_name, data in classifier_data.items():
            if data['experiments']:
                f1_scores = [exp['f1_score_mean'] for exp in data['experiments']]
                f1_data_by_classifier.append(f1_scores)
                classifier_labels.append(clf_name.upper())

        if f1_data_by_classifier:
            bp = ax3.boxplot(f1_data_by_classifier, labels=classifier_labels, patch_artist=True)
            for i, box in enumerate(bp['boxes']):
                box.set_facecolor(chart_colors[i])
                box.set_alpha(0.7)

            ax3.set_xlabel('Classifiers')
            ax3.set_ylabel('F1-Score')
            ax3.set_title('F1-Score Distribution Comparison')
            ax3.grid(True, alpha=0.3)

        # 4. Training time karşılaştırması
        ax4 = axes[1, 1]
        avg_training_times = []
        for clf_name, data in classifier_data.items():
            if data['experiments']:
                avg_time = np.mean([exp['training_time_mean'] for exp in data['experiments']])
                avg_training_times.append(avg_time)

        bars = ax4.bar(classifier_names, avg_training_times, color=chart_colors, alpha=0.8)
        ax4.set_xlabel('Classifiers')
        ax4.set_ylabel('Average Training Time (seconds)')
        ax4.set_title('Training Time Comparison')
        ax4.grid(True, alpha=0.3)

        for bar, time_val in zip(bars, avg_training_times):
            ax4.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.1,
                     f'{time_val:.2f}s', ha='center', va='bottom', fontsize=8)

        plt.suptitle('CLASSIFIER COMPREHENSIVE COMPARISON', fontsize=16, fontweight='bold')
        plt.tight_layout()
        plt.savefig(comparison_dir / "classifier_comparison.png", dpi=300, bbox_inches='tight')
        plt.close()

    def _create_classifier_comparison_csv(self, classifier_data, comparison_dir):
        """Sınıflandırıcı karşılaştırma CSV'si"""

        comparison_data = []

        for clf_name, data in classifier_data.items():
            if data['experiments']:
                experiments = data['experiments']

                # Temel metrikler
                f1_scores = [exp['f1_score_mean'] for exp in experiments]
                accuracies = [exp['accuracy_mean'] for exp in experiments]
                precisions = [exp['precision_mean'] for exp in experiments]
                recalls = [exp['recall_mean'] for exp in experiments]
                aucs = [exp['auc_mean'] for exp in experiments]
                training_times = [exp['training_time_mean'] for exp in experiments]

                row = {
                    'Classifier': clf_name,
                    'Total_Experiments': len(experiments),

                    # F1-Score stats
                    'Avg_F1_Score': np.mean(f1_scores),
                    'Std_F1_Score': np.std(f1_scores),
                    'Best_F1_Score': max(f1_scores),
                    'Worst_F1_Score': min(f1_scores),
                    'CV_F1_Score': np.std(f1_scores) / np.mean(f1_scores) if np.mean(f1_scores) > 0 else 0,

                    # Other metrics
                    'Avg_Accuracy': np.mean(accuracies),
                    'Avg_Precision': np.mean(precisions),
                    'Avg_Recall': np.mean(recalls),
                    'Avg_AUC': np.mean(aucs),

                    # Training time
                    'Avg_Training_Time': np.mean(training_times),
                    'Min_Training_Time': min(training_times),
                    'Max_Training_Time': max(training_times),

                    # Competition stats
                    'Win_Count': sum(1 for exp in experiments if exp['is_best_overall']),
                    'Win_Rate_Percent': sum(1 for exp in experiments if exp['is_best_overall']) / len(
                        experiments) * 100,

                    # Diversity stats
                    'Datasets_Count': len(set(exp['dataset_name'] for exp in experiments)),
                    'Balancers_Count': len(set(exp['balancer_name'] for exp in experiments)),
                    'Optuna_Optimizations': len(data['optuna_params']),

                    # Performance classification
                    'Performance_Class': self._classify_performance(np.mean(f1_scores)),
                    'Consistency_Class': self._classify_consistency(
                        np.std(f1_scores) / np.mean(f1_scores) if np.mean(f1_scores) > 0 else 1),
                    'Speed_Class': self._classify_speed(np.mean(training_times))
                }
                comparison_data.append(row)

        comparison_df = pd.DataFrame(comparison_data)
        comparison_df = comparison_df.sort_values('Avg_F1_Score', ascending=False)

        csv_path = comparison_dir / "classifier_comparison_summary.csv"
        comparison_df.to_csv(csv_path, index=False, float_format='%.6f')

        print(f"  📊 Classifier comparison CSV saved: {csv_path}")

    def _classify_performance(self, avg_f1):
        """Performans sınıflandırması"""
        if avg_f1 >= 0.9:
            return "Excellent"
        elif avg_f1 >= 0.8:
            return "Good"
        elif avg_f1 >= 0.7:
            return "Moderate"
        elif avg_f1 >= 0.6:
            return "Below Average"
        else:
            return "Poor"

    def _classify_consistency(self, cv):
        """Tutarlılık sınıflandırması"""
        if cv <= 0.05:
            return "Very Consistent"
        elif cv <= 0.1:
            return "Consistent"
        elif cv <= 0.2:
            return "Moderately Consistent"
        else:
            return "Inconsistent"

    def _classify_speed(self, avg_time):
        """Hız sınıflandırması"""
        if avg_time < 1:
            return "Very Fast"
        elif avg_time < 5:
            return "Fast"
        elif avg_time < 30:
            return "Moderate"
        elif avg_time < 120:
            return "Slow"
        else:
            return "Very Slow"

    def _create_classifier_comparison_report(self, classifier_data, comparison_dir):
        """Karşılaştırma raporu oluştur"""

        report_path = comparison_dir / "classifier_comparison_report.txt"

        with open(report_path, 'w', encoding='utf-8') as f:
            f.write("CLASSIFIER COMPARISON ANALYSIS REPORT\n")
            f.write("=" * 50 + "\n\n")

            f.write(f"ANALYSIS OVERVIEW:\n")
            f.write(f"• Number of classifiers compared: {len(classifier_data)}\n")
            f.write(
                f"• Total experiments analyzed: {sum(len(data['experiments']) for data in classifier_data.values())}\n")
            f.write(f"• Analysis date: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n\n")

            # Classifier rankings
            classifier_rankings = []
            for clf_name, data in classifier_data.items():
                if data['experiments']:
                    experiments = data['experiments']
                    avg_f1 = np.mean([exp['f1_score_mean'] for exp in experiments])
                    win_rate = sum(1 for exp in experiments if exp['is_best_overall']) / len(experiments) * 100
                    classifier_rankings.append((clf_name, avg_f1, win_rate))

            classifier_rankings.sort(key=lambda x: x[1], reverse=True)  # Sort by F1-score

            f.write("CLASSIFIER RANKING (by Average F1-Score):\n")
            for rank, (clf_name, avg_f1, win_rate) in enumerate(classifier_rankings, 1):
                f.write(f"{rank}. {clf_name.upper()}: {avg_f1:.4f} F1-Score, {win_rate:.1f}% Win Rate\n")

            # Best classifier analysis
            if classifier_rankings:
                best_clf_name, best_f1, best_win_rate = classifier_rankings[0]
                f.write(f"\nBEST OVERALL CLASSIFIER: {best_clf_name.upper()}\n")
                f.write(f"• Average F1-Score: {best_f1:.4f}\n")
                f.write(f"• Win Rate: {best_win_rate:.1f}%\n")
                f.write(f"• Performance Class: {self._classify_performance(best_f1)}\n")

                # Best combination for best classifier
                best_exp = max(classifier_data[best_clf_name]['experiments'],
                               key=lambda x: x['f1_score_mean'])
                f.write(f"• Best combination: {best_exp['dataset_name']} + {best_exp['balancer_name']}\n")
                f.write(f"• Best score: {best_exp['f1_score_mean']:.4f}\n")

            # Speed comparison
            f.write(f"\nTRAINING SPEED COMPARISON:\n")
            speed_rankings = []
            for clf_name, data in classifier_data.items():
                if data['experiments']:
                    avg_time = np.mean([exp['training_time_mean'] for exp in data['experiments']])
                    speed_rankings.append((clf_name, avg_time))

            speed_rankings.sort(key=lambda x: x[1])  # Sort by time (ascending)

            for rank, (clf_name, avg_time) in enumerate(speed_rankings, 1):
                speed_class = self._classify_speed(avg_time)
                f.write(f"{rank}. {clf_name.upper()}: {avg_time:.2f}s ({speed_class})\n")

            # Recommendations
            f.write(f"\nRECOMMENDATIONS:\n")

            if len(classifier_rankings) >= 1:
                best_clf = classifier_rankings[0][0]
                f.write(f"• For best overall performance: {best_clf.upper()}\n")

            if len(speed_rankings) >= 1:
                fastest_clf = speed_rankings[0][0]
                f.write(f"• For fastest training: {fastest_clf.upper()}\n")

            # Consistency recommendations
            consistency_rankings = []
            for clf_name, data in classifier_data.items():
                if data['experiments']:
                    f1_scores = [exp['f1_score_mean'] for exp in data['experiments']]
                    cv = np.std(f1_scores) / np.mean(f1_scores) if np.mean(f1_scores) > 0 else 1
                    consistency_rankings.append((clf_name, cv))

            consistency_rankings.sort(key=lambda x: x[1])  # Sort by CV (ascending)

            if consistency_rankings:
                most_consistent_clf = consistency_rankings[0][0]
                f.write(f"• For most consistent performance: {most_consistent_clf.upper()}\n")

            f.write(f"\nSESSION INFO:\n")
            f.write(f"• Session directory: {self.session_dir}\n")

        print(f"  📋 Comparison report saved: {report_path}")

    def fix_optuna_parameter_extraction(self, analyzer_results):
        """Optuna parametrelerini doğru şekilde çıkar ve kaydet"""

        print("🔧 Fixing Optuna parameter extraction...")

        optuna_data = {}

        # analyzer_results'tan Optuna verilerini çıkar
        if hasattr(analyzer_results, 'experiment_summary'):
            for result in analyzer_results.experiment_summary:
                dataset_name = result.get('dataset_name', 'unknown')
                balancer_name = result.get('balancer_name', 'unknown')

                # Optuna study sonuçlarını ara
                if 'optuna_study' in result:
                    study = result['optuna_study']
                    best_trial = study.best_trial if hasattr(study, 'best_trial') else None

                    if best_trial:
                        # Her model için ayrı ayrı parametreleri çıkar
                        for model_name in result.get('all_model_results', {}).keys():
                            if model_name not in optuna_data:
                                optuna_data[model_name] = []

                            optuna_entry = {
                                'dataset': dataset_name,
                                'balancer': balancer_name,
                                'trial_number': best_trial.number,
                                'best_score': best_trial.value,
                                'best_params': {},
                                'all_trials_count': len(study.trials),
                                'study_direction': study.direction.name if hasattr(study, 'direction') else 'maximize',
                                'optimization_time': getattr(best_trial, 'duration', None),
                                'trial_timestamp': getattr(best_trial, 'datetime_start', datetime.now())
                            }

                            # Model-specific parametreleri filtrele
                            for param_name, param_value in best_trial.params.items():
                                if param_name.startswith(f'{model_name}_') or model_name in param_name.lower():
                                    clean_param_name = param_name.replace(f'{model_name}_', '')
                                    optuna_entry['best_params'][clean_param_name] = param_value

                            optuna_data[model_name].append(optuna_entry)

                # Alternatif: best_params alanından çıkar
                elif 'best_params' in result:
                    for model_name, model_params in result['best_params'].items():
                        if model_name not in optuna_data:
                            optuna_data[model_name] = []

                        optuna_entry = {
                            'dataset': dataset_name,
                            'balancer': balancer_name,
                            'trial_number': result.get('num_trials', 1),
                            'best_score': result.get('all_model_results', {}).get(model_name, {}).get('f1_score_mean',
                                                                                                      0),
                            'best_params': model_params,
                            'all_trials_count': result.get('num_trials', 1),
                            'study_direction': 'maximize',
                            'optimization_time': result.get('execution_time_mean', 0),
                            'trial_timestamp': datetime.now()
                        }

                        optuna_data[model_name].append(optuna_entry)

        # Optuna verilerini kaydet
        self._save_enhanced_optuna_parameters(optuna_data)

        return optuna_data

    def _save_enhanced_optuna_parameters(self, optuna_data):
        """Gelişmiş Optuna parametre kaydetme"""

        for model_name, model_optuna_data in optuna_data.items():
            if not model_optuna_data:
                print(f"  ⚠️ No Optuna data for {model_name}")
                continue

            model_dir = self.session_dir / model_name.lower()
            model_dir.mkdir(parents=True, exist_ok=True)

            # 1. Detaylı JSON kaydet
            optuna_json_path = model_dir / f"{model_name}_optuna_detailed.json"

            detailed_summary = {
                'model_name': model_name,
                'total_optimizations': len(model_optuna_data),
                'optimization_details': model_optuna_data,
                'best_overall': max(model_optuna_data, key=lambda x: x['best_score']) if model_optuna_data else None,
                'parameter_statistics': self._calculate_parameter_statistics(model_optuna_data),
                'analysis_timestamp': datetime.now().strftime('%Y-%m-%d %H:%M:%S'),
                'session_id': str(self.session_dir.name)
            }

            with open(optuna_json_path, 'w', encoding='utf-8') as f:
                json.dump(detailed_summary, f, indent=2, ensure_ascii=False, default=str)

            # 2. CSV format kaydet
            optuna_csv_path = model_dir / f"{model_name}_optuna_detailed.csv"

            csv_data = []
            for entry in model_optuna_data:
                row = {
                    'Dataset': entry['dataset'],
                    'Balancer': entry['balancer'],
                    'Trial_Number': entry['trial_number'],
                    'Best_Score': entry['best_score'],
                    'All_Trials_Count': entry['all_trials_count'],
                    'Study_Direction': entry['study_direction'],
                    'Optimization_Time_Sec': entry['optimization_time'],
                    'Timestamp': entry['trial_timestamp']
                }

                # Parametreleri ayrı sütunlar olarak ekle
                for param_name, param_value in entry['best_params'].items():
                    row[f'Param_{param_name}'] = param_value

                csv_data.append(row)

            if csv_data:
                df = pd.DataFrame(csv_data)
                df.to_csv(optuna_csv_path, index=False)

                print(f"  🔧 Enhanced Optuna data saved for {model_name}:")
                print(f"      JSON: {optuna_json_path}")
                print(f"      CSV:  {optuna_csv_path}")
                print(f"      Optimizations: {len(model_optuna_data)}")

    def _calculate_parameter_statistics(self, optuna_data):
        """Parametre istatistiklerini hesapla"""

        param_stats = {}

        # Tüm parametreleri topla
        all_params = {}
        for entry in optuna_data:
            for param_name, param_value in entry['best_params'].items():
                if param_name not in all_params:
                    all_params[param_name] = []
                all_params[param_name].append(param_value)

        # Her parametre için istatistik hesapla
        for param_name, param_values in all_params.items():
            if param_values:
                if isinstance(param_values[0], (int, float)):
                    param_stats[param_name] = {
                        'type': 'numerical',
                        'count': len(param_values),
                        'mean': np.mean(param_values),
                        'std': np.std(param_values),
                        'min': min(param_values),
                        'max': max(param_values),
                        'median': np.median(param_values)
                    }
                else:
                    unique_values = list(set(param_values))
                    value_counts = {val: param_values.count(val) for val in unique_values}
                    param_stats[param_name] = {
                        'type': 'categorical',
                        'count': len(param_values),
                        'unique_values': unique_values,
                        'value_counts': value_counts,
                        'most_common': max(value_counts, key=value_counts.get)
                    }

        return param_stats

    def create_resource_analysis(self, analyzer_results):
        """Resource kullanım analizi oluştur"""

        print("\n💾 Creating resource usage analysis...")

        # Resource data topla
        resource_data = self._extract_resource_data(analyzer_results)

        if not resource_data['experiments']:
            print("  ⚠️ No resource data available")
            return

        # Resource analysis klasörü oluştur
        resource_dir = self.session_dir / "resource_analysis"
        resource_dir.mkdir(parents=True, exist_ok=True)

        # 1. Resource CSV oluştur
        self._create_resource_csv(resource_data, resource_dir)

        # 2. Resource görselleştirmeleri oluştur
        self._create_resource_visualizations(resource_data, resource_dir)

        # 3. Resource raporu oluştur
        self._create_resource_report(resource_data, resource_dir)

        print(f"  ✅ Resource analysis saved to: {resource_dir}")

    def _extract_resource_data(self, analyzer_results):
        """Resource verilerini çıkar"""

        resource_data = {
            'experiments': [],
            'by_model': {},
            'by_dataset': {},
            'by_balancer': {},
            'system_info': self._get_system_info()
        }

        if hasattr(analyzer_results, 'experiment_summary'):
            for result in analyzer_results.experiment_summary:

                # Ana experiment verisi
                experiment = {
                    'dataset_name': result.get('dataset_name', 'unknown'),
                    'balancer_name': result.get('balancer_name', 'unknown'),
                    'num_trials': result.get('num_trials', 1),
                    'total_execution_time': result.get('execution_time_mean', 0),
                    'execution_time_std': result.get('execution_time_std', 0),
                    'timestamp': result.get('timestamp', datetime.now()),
                    'models': {}
                }

                # Model-specific resource data
                if 'all_model_results' in result:
                    for model_name, model_metrics in result['all_model_results'].items():
                        model_resource = {
                            'training_time_mean': model_metrics.get('training_time_mean', 0),
                            'training_time_std': model_metrics.get('training_time_std', 0),
                            'memory_usage': model_metrics.get('memory_usage', 0),
                            'cpu_usage': model_metrics.get('cpu_usage', 0),
                            'prediction_time': model_metrics.get('prediction_time', 0),
                            'model_size': model_metrics.get('model_size', 0),
                            'fit_time': model_metrics.get('fit_time', 0),
                            'score_time': model_metrics.get('score_time', 0)
                        }

                        experiment['models'][model_name] = model_resource

                        # Model bazında toplama
                        if model_name not in resource_data['by_model']:
                            resource_data['by_model'][model_name] = []
                        resource_data['by_model'][model_name].append({
                            'dataset': experiment['dataset_name'],
                            'balancer': experiment['balancer_name'],
                            **model_resource
                        })

                resource_data['experiments'].append(experiment)

                # Dataset bazında toplama
                dataset = experiment['dataset_name']
                if dataset not in resource_data['by_dataset']:
                    resource_data['by_dataset'][dataset] = []
                resource_data['by_dataset'][dataset].append(experiment)

                # Balancer bazında toplama
                balancer = experiment['balancer_name']
                if balancer not in resource_data['by_balancer']:
                    resource_data['by_balancer'][balancer] = []
                resource_data['by_balancer'][balancer].append(experiment)

        return resource_data

    def _get_system_info(self):
        """Sistem bilgilerini topla"""

        import platform
        import psutil

        system_info = {
            'platform': platform.platform(),
            'processor': platform.processor(),
            'python_version': platform.python_version(),
            'cpu_count': psutil.cpu_count(),
            'cpu_count_logical': psutil.cpu_count(logical=True),
            'memory_total_gb': psutil.virtual_memory().total / (1024 ** 3),
            'memory_available_gb': psutil.virtual_memory().available / (1024 ** 3),
            'disk_usage_gb': psutil.disk_usage('/').total / (1024 ** 3),
            'analysis_timestamp': datetime.now().strftime('%Y-%m-%d %H:%M:%S')
        }

        return system_info

    def _create_resource_csv(self, resource_data, resource_dir):
        """Resource CSV dosyası oluştur"""

        csv_data = []

        for experiment in resource_data['experiments']:
            base_row = {
                'Dataset': experiment['dataset_name'],
                'Balancer': experiment['balancer_name'],
                'Num_Trials': experiment['num_trials'],
                'Total_Execution_Time': experiment['total_execution_time'],
                'Execution_Time_Std': experiment['execution_time_std'],
                'Timestamp': experiment['timestamp']
            }

            # Her model için ayrı satır
            for model_name, model_resource in experiment['models'].items():
                row = base_row.copy()
                row['Model'] = model_name

                # Model resource metrikleri ekle
                row.update({
                    'Training_Time_Mean': model_resource['training_time_mean'],
                    'Training_Time_Std': model_resource['training_time_std'],
                    'Memory_Usage_MB': model_resource['memory_usage'],
                    'CPU_Usage_Percent': model_resource['cpu_usage'],
                    'Prediction_Time_Ms': model_resource['prediction_time'],
                    'Model_Size_KB': model_resource['model_size'],
                    'Fit_Time_Sec': model_resource['fit_time'],
                    'Score_Time_Sec': model_resource['score_time']
                })

                # Efficiency metrikleri hesapla
                if model_resource['training_time_mean'] > 0:
                    row['Time_Efficiency'] = 1 / model_resource['training_time_mean']
                else:
                    row['Time_Efficiency'] = 0

                if model_resource['memory_usage'] > 0:
                    row['Memory_Efficiency'] = 1 / model_resource['memory_usage']
                else:
                    row['Memory_Efficiency'] = 0

                csv_data.append(row)

        if csv_data:
            df = pd.DataFrame(csv_data)
            csv_path = resource_dir / "resource_usage_detailed.csv"
            df.to_csv(csv_path, index=False, float_format='%.6f')

            print(f"  📄 Resource CSV saved: {csv_path}")
            print(f"      • {len(csv_data)} resource records")

        return df if csv_data else pd.DataFrame()

    def _create_resource_visualizations(self, resource_data, resource_dir):
        """Resource görselleştirmeleri oluştur"""

        # Resource CSV'den veri al
        csv_path = resource_dir / "resource_usage_detailed.csv"
        if not csv_path.exists():
            print("  ⚠️ No resource CSV found for visualization")
            return

        df = pd.read_csv(csv_path)
        if df.empty:
            print("  ⚠️ Empty resource data for visualization")
            return

        # 1. Training Time Analysis
        self._create_training_time_resource_png(df, resource_dir)

        # 2. Memory Usage Analysis
        self._create_memory_usage_resource_png(df, resource_dir)

        # 3. Model Efficiency Comparison
        self._create_efficiency_comparison_png(df, resource_dir)

        # 4. Resource Consumption by Dataset/Balancer
        self._create_resource_breakdown_png(df, resource_dir)

    def _create_training_time_resource_png(self, df, resource_dir):
        """Training time resource analizi"""

        fig, axes = plt.subplots(2, 2, figsize=(16, 12))

        # 1. Training time by model
        ax1 = axes[0, 0]
        if 'Model' in df.columns and 'Training_Time_Mean' in df.columns:
            model_times = df.groupby('Model')['Training_Time_Mean'].agg(['mean', 'std'])
            model_times['mean'].plot(kind='bar', ax=ax1, yerr=model_times['std'],
                                     capsize=5, color='skyblue', alpha=0.7)
            ax1.set_title('Average Training Time by Model')
            ax1.set_ylabel('Training Time (seconds)')
            ax1.tick_params(axis='x', rotation=45)
            ax1.grid(True, alpha=0.3)

        # 2. Training time distribution
        ax2 = axes[0, 1]
        if 'Training_Time_Mean' in df.columns:
            training_times = df['Training_Time_Mean'].dropna()
            if not training_times.empty:
                ax2.hist(training_times, bins=15, alpha=0.7, color='lightgreen', edgecolor='black')
                ax2.axvline(training_times.mean(), color='red', linestyle='--',
                            label=f'Mean: {training_times.mean():.2f}s')
                ax2.set_xlabel('Training Time (seconds)')
                ax2.set_ylabel('Frequency')
                ax2.set_title('Training Time Distribution')
                ax2.legend()
                ax2.grid(True, alpha=0.3)

        # 3. Training time by dataset
        ax3 = axes[1, 0]
        if 'Dataset' in df.columns and 'Training_Time_Mean' in df.columns:
            dataset_times = df.groupby('Dataset')['Training_Time_Mean'].mean().sort_values()
            dataset_times.plot(kind='barh', ax=ax3, color='orange', alpha=0.7)
            ax3.set_title('Average Training Time by Dataset')
            ax3.set_xlabel('Training Time (seconds)')
            ax3.grid(True, alpha=0.3)

        # 4. Model vs Dataset heatmap
        ax4 = axes[1, 1]
        if all(col in df.columns for col in ['Model', 'Dataset', 'Training_Time_Mean']):
            try:
                heatmap_data = df.pivot_table(values='Training_Time_Mean',
                                              index='Model',
                                              columns='Dataset',
                                              aggfunc='mean')
                if not heatmap_data.empty:
                    sns.heatmap(heatmap_data, annot=True, fmt='.2f', cmap='YlOrRd',
                                ax=ax4, cbar_kws={'label': 'Training Time (s)'})
                    ax4.set_title('Training Time Heatmap: Model vs Dataset')
            except Exception:
                ax4.text(0.5, 0.5, 'Heatmap generation failed',
                         ha='center', va='center', transform=ax4.transAxes)

        plt.suptitle('TRAINING TIME RESOURCE ANALYSIS', fontsize=16, fontweight='bold')
        plt.tight_layout()
        plt.savefig(resource_dir / "resource_01_training_time.png", dpi=300, bbox_inches='tight')
        plt.close()

    def _create_memory_usage_resource_png(self, df, resource_dir):
        """Memory usage resource analizi"""

        fig, axes = plt.subplots(2, 2, figsize=(16, 12))

        # 1. Memory usage by model
        ax1 = axes[0, 0]
        if 'Model' in df.columns and 'Memory_Usage_MB' in df.columns:
            memory_data = df[df['Memory_Usage_MB'] > 0]  # Sadece geçerli değerler
            if not memory_data.empty:
                model_memory = memory_data.groupby('Model')['Memory_Usage_MB'].mean()
                model_memory.plot(kind='bar', ax=ax1, color='lightcoral', alpha=0.7)
                ax1.set_title('Average Memory Usage by Model')
                ax1.set_ylabel('Memory Usage (MB)')
                ax1.tick_params(axis='x', rotation=45)
                ax1.grid(True, alpha=0.3)

        # 2. Model size comparison
        ax2 = axes[0, 1]
        if 'Model' in df.columns and 'Model_Size_KB' in df.columns:
            size_data = df[df['Model_Size_KB'] > 0]
            if not size_data.empty:
                model_sizes = size_data.groupby('Model')['Model_Size_KB'].mean()
                model_sizes.plot(kind='pie', ax=ax2, autopct='%1.1f%%')
                ax2.set_title('Model Size Distribution')
                ax2.set_ylabel('')

        # 3. Memory vs Training Time scatter
        ax3 = axes[1, 0]
        if all(col in df.columns for col in ['Memory_Usage_MB', 'Training_Time_Mean']):
            valid_data = df[(df['Memory_Usage_MB'] > 0) & (df['Training_Time_Mean'] > 0)]
            if not valid_data.empty:
                models = valid_data['Model'].unique() if 'Model' in valid_data.columns else ['Unknown']
                colors = plt.cm.Set3(np.linspace(0, 1, len(models)))

                for i, model in enumerate(models):
                    model_data = valid_data[
                        valid_data['Model'] == model] if 'Model' in valid_data.columns else valid_data
                    if not model_data.empty:
                        ax3.scatter(model_data['Memory_Usage_MB'], model_data['Training_Time_Mean'],
                                    alpha=0.7, s=60, label=model, color=colors[i])

                ax3.set_xlabel('Memory Usage (MB)')
                ax3.set_ylabel('Training Time (seconds)')
                ax3.set_title('Memory Usage vs Training Time')
                ax3.legend()
                ax3.grid(True, alpha=0.3)

        # 4. Resource efficiency ranking
        ax4 = axes[1, 1]
        if all(col in df.columns for col in ['Model', 'Time_Efficiency', 'Memory_Efficiency']):
            efficiency_data = df[df['Time_Efficiency'] > 0]
            if not efficiency_data.empty:
                model_eff = efficiency_data.groupby('Model').agg({
                    'Time_Efficiency': 'mean',
                    'Memory_Efficiency': 'mean'
                })

                scatter = ax4.scatter(model_eff['Memory_Efficiency'], model_eff['Time_Efficiency'],
                                      s=100, alpha=0.7, c=range(len(model_eff)), cmap='viridis')

                for i, (model, row) in enumerate(model_eff.iterrows()):
                    ax4.annotate(model, (row['Memory_Efficiency'], row['Time_Efficiency']),
                                 xytext=(5, 5), textcoords='offset points')

                ax4.set_xlabel('Memory Efficiency')
                ax4.set_ylabel('Time Efficiency')
                ax4.set_title('Resource Efficiency Comparison\n(Top-right = Best)')
                ax4.grid(True, alpha=0.3)

        plt.suptitle('MEMORY & RESOURCE USAGE ANALYSIS', fontsize=16, fontweight='bold')
        plt.tight_layout()
        plt.savefig(resource_dir / "resource_02_memory_usage.png", dpi=300, bbox_inches='tight')
        plt.close()

    def _create_efficiency_comparison_png(self, df, resource_dir):
        """Model efficiency karşılaştırması"""

        fig, axes = plt.subplots(2, 2, figsize=(16, 12))

        # 1. Speed ranking
        ax1 = axes[0, 0]
        if 'Model' in df.columns and 'Training_Time_Mean' in df.columns:
            model_speed = df.groupby('Model')['Training_Time_Mean'].mean().sort_values()
            colors = ['green' if time < 5 else 'orange' if time < 30 else 'red'
                      for time in model_speed.values]
            model_speed.plot(kind='barh', ax=ax1, color=colors, alpha=0.7)
            ax1.set_title('Model Speed Ranking (Faster = Better)')
            ax1.set_xlabel('Average Training Time (seconds)')
            ax1.grid(True, alpha=0.3)

        # 2. Prediction speed
        ax2 = axes[0, 1]
        if 'Model' in df.columns and 'Prediction_Time_Ms' in df.columns:
            pred_data = df[df['Prediction_Time_Ms'] > 0]
            if not pred_data.empty:
                model_pred_speed = pred_data.groupby('Model')['Prediction_Time_Ms'].mean()
                model_pred_speed.plot(kind='bar', ax=ax2, color='lightblue', alpha=0.7)
                ax2.set_title('Prediction Speed by Model')
                ax2.set_ylabel('Prediction Time (ms)')
                ax2.tick_params(axis='x', rotation=45)
                ax2.grid(True, alpha=0.3)

        # 3. Resource consumption per trial
        ax3 = axes[1, 0]
        if all(col in df.columns for col in ['Model', 'Num_Trials', 'Training_Time_Mean']):
            df['Time_Per_Trial'] = df['Training_Time_Mean'] / df['Num_Trials']
            time_per_trial = df.groupby('Model')['Time_Per_Trial'].mean().sort_values()
            time_per_trial.plot(kind='bar', ax=ax3, color='gold', alpha=0.7)
            ax3.set_title('Training Time per Trial')
            ax3.set_ylabel('Time per Trial (seconds)')
            ax3.tick_params(axis='x', rotation=45)
            ax3.grid(True, alpha=0.3)

        # 4. Overall efficiency score
        ax4 = axes[1, 1]
        if 'Model' in df.columns:
            # Composite efficiency score hesapla
            model_scores = {}
            for model in df['Model'].unique():
                model_data = df[df['Model'] == model]

                # Normalize edilmiş metrikler (lower is better için inverse)
                avg_train_time = model_data['Training_Time_Mean'].mean()
                avg_memory = model_data['Memory_Usage_MB'].mean() if model_data['Memory_Usage_MB'].max() > 0 else 1
                avg_pred_time = model_data['Prediction_Time_Ms'].mean() if model_data[
                                                                               'Prediction_Time_Ms'].max() > 0 else 1

                # Efficiency score (higher is better)
                efficiency_score = (1 / avg_train_time if avg_train_time > 0 else 0) * 0.5 + \
                                   (1 / avg_memory if avg_memory > 0 else 0) * 0.3 + \
                                   (1 / avg_pred_time if avg_pred_time > 0 else 0) * 0.2

                model_scores[model] = efficiency_score

            if model_scores:
                efficiency_series = pd.Series(model_scores).sort_values(ascending=False)
                colors = plt.cm.RdYlGn(np.linspace(0.3, 0.9, len(efficiency_series)))
                efficiency_series.plot(kind='bar', ax=ax4, color=colors, alpha=0.8)
                ax4.set_title('Overall Efficiency Score\n(Higher = Better)')
                ax4.set_ylabel('Efficiency Score')
                ax4.tick_params(axis='x', rotation=45)
                ax4.grid(True, alpha=0.3)

        plt.suptitle('MODEL EFFICIENCY COMPARISON', fontsize=16, fontweight='bold')
        plt.tight_layout()
        plt.savefig(resource_dir / "resource_03_efficiency_comparison.png", dpi=300, bbox_inches='tight')
        plt.close()

    def _create_resource_breakdown_png(self, df, resource_dir):
        """Resource breakdown by dataset and balancer"""

        fig, axes = plt.subplots(2, 2, figsize=(16, 12))

        # 1. Total time by dataset
        ax1 = axes[0, 0]
        if all(col in df.columns for col in ['Dataset', 'Training_Time_Mean']):
            dataset_total_time = df.groupby('Dataset')['Training_Time_Mean'].sum().sort_values(ascending=False)
            dataset_total_time.plot(kind='bar', ax=ax1, color='steelblue', alpha=0.7)
            ax1.set_title('Total Training Time by Dataset')
            ax1.set_ylabel('Total Training Time (seconds)')
            ax1.tick_params(axis='x', rotation=45)
            ax1.grid(True, alpha=0.3)

        # 2. Resource usage by balancer
        ax2 = axes[0, 1]
        if all(col in df.columns for col in ['Balancer', 'Training_Time_Mean']):
            balancer_time = df.groupby('Balancer')['Training_Time_Mean'].mean().sort_values()
            balancer_time.plot(kind='barh', ax=ax2, color='lightgreen', alpha=0.7)
            ax2.set_title('Average Training Time by Balancer')
            ax2.set_xlabel('Training Time (seconds)')
            ax2.grid(True, alpha=0.3)

        # 3. Dataset complexity (time vs trials)
        ax3 = axes[1, 0]
        if all(col in df.columns for col in ['Dataset', 'Num_Trials', 'Training_Time_Mean']):
            dataset_complexity = df.groupby('Dataset').agg({
                'Training_Time_Mean': 'mean',
                'Num_Trials': 'mean'
            })

            scatter = ax3.scatter(dataset_complexity['Num_Trials'], dataset_complexity['Training_Time_Mean'],
                                  s=100, alpha=0.7, c=range(len(dataset_complexity)), cmap='plasma')

            for dataset, row in dataset_complexity.iterrows():
                ax3.annotate(dataset[:8], (row['Num_Trials'], row['Training_Time_Mean']),
                             xytext=(5, 5), textcoords='offset points', fontsize=8)

            ax3.set_xlabel('Average Number of Trials')
            ax3.set_ylabel('Average Training Time (seconds)')
            ax3.set_title('Dataset Complexity Analysis')
            ax3.grid(True, alpha=0.3)

        # 4. Resource usage timeline (if timestamp available)
        ax4 = axes[1, 1]
        if 'Timestamp' in df.columns and 'Training_Time_Mean' in df.columns:
            try:
                df['Timestamp'] = pd.to_datetime(df['Timestamp'])
                timeline_data = df.sort_values('Timestamp')

                # Cumulative training time
                timeline_data['Cumulative_Time'] = timeline_data['Training_Time_Mean'].cumsum()

                ax4.plot(range(len(timeline_data)), timeline_data['Cumulative_Time'],
                         marker='o', linewidth=2, markersize=4, color='purple', alpha=0.7)
                ax4.set_xlabel('Experiment Order')
                ax4.set_ylabel('Cumulative Training Time (seconds)')
                ax4.set_title('Resource Usage Timeline')
                ax4.grid(True, alpha=0.3)

            except Exception:
                # Fallback: Simple resource distribution
                if 'Model' in df.columns:
                    model_counts = df['Model'].value_counts()
                    model_counts.plot(kind='pie', ax=ax4, autopct='%1.1f%%')
                    ax4.set_title('Experiment Distribution by Model')
                    ax4.set_ylabel('')

        plt.suptitle('RESOURCE BREAKDOWN ANALYSIS', fontsize=16, fontweight='bold')
        plt.tight_layout()
        plt.savefig(resource_dir / "resource_04_breakdown.png", dpi=300, bbox_inches='tight')
        plt.close()

    def _create_resource_report(self, resource_data, resource_dir):
        """Resource analiz raporu oluştur"""

        report_path = resource_dir / "resource_analysis_report.txt"

        with open(report_path, 'w', encoding='utf-8') as f:
            f.write("RESOURCE USAGE ANALYSIS REPORT\n")
            f.write("=" * 50 + "\n\n")

            # System Info
            system_info = resource_data['system_info']
            f.write("SYSTEM INFORMATION:\n")
            f.write(f"• Platform: {system_info['platform']}\n")
            f.write(f"• Processor: {system_info['processor']}\n")
            f.write(f"• Python Version: {system_info['python_version']}\n")
            f.write(f"• CPU Cores: {system_info['cpu_count']} physical, {system_info['cpu_count_logical']} logical\n")
            f.write(f"• Total Memory: {system_info['memory_total_gb']:.2f} GB\n")
            f.write(f"• Available Memory: {system_info['memory_available_gb']:.2f} GB\n")
            f.write(f"• Disk Space: {system_info['disk_usage_gb']:.2f} GB\n\n")

            # Overall Statistics
            total_experiments = len(resource_data['experiments'])
            total_execution_time = sum(exp['total_execution_time'] for exp in resource_data['experiments'])

            f.write("OVERALL RESOURCE USAGE:\n")
            f.write(f"• Total experiments: {total_experiments}\n")
            f.write(
                f"• Total execution time: {total_execution_time:.2f} seconds ({total_execution_time / 60:.1f} minutes)\n")
            f.write(f"• Average time per experiment: {total_execution_time / total_experiments:.2f} seconds\n")

            # Model-wise analysis
            f.write(f"\nMODEL RESOURCE ANALYSIS:\n")
            for model_name, model_resources in resource_data['by_model'].items():
                if model_resources:
                    training_times = [r['training_time_mean'] for r in model_resources if r['training_time_mean'] > 0]
                    memory_usages = [r['memory_usage'] for r in model_resources if r['memory_usage'] > 0]

                    f.write(f"\n{model_name.upper()}:\n")
                    f.write(f"  • Experiments: {len(model_resources)}\n")

                    if training_times:
                        f.write(f"  • Avg training time: {np.mean(training_times):.3f}s\n")
                        f.write(f"  • Min training time: {min(training_times):.3f}s\n")
                        f.write(f"  • Max training time: {max(training_times):.3f}s\n")
                        f.write(f"  • Training time std: {np.std(training_times):.3f}s\n")

                    if memory_usages:
                        f.write(f"  • Avg memory usage: {np.mean(memory_usages):.1f} MB\n")
                        f.write(f"  • Max memory usage: {max(memory_usages):.1f} MB\n")

            # Dataset complexity analysis
            f.write(f"\nDATASET COMPLEXITY (by resource usage):\n")
            dataset_complexity = {}
            for dataset_name, dataset_exps in resource_data['by_dataset'].items():
                total_time = sum(exp['total_execution_time'] for exp in dataset_exps)
                avg_time = total_time / len(dataset_exps) if dataset_exps else 0
                dataset_complexity[dataset_name] = avg_time

            sorted_datasets = sorted(dataset_complexity.items(), key=lambda x: x[1], reverse=True)
            for rank, (dataset, avg_time) in enumerate(sorted_datasets, 1):
                complexity_level = "High" if avg_time > 30 else "Medium" if avg_time > 10 else "Low"
                f.write(f"  {rank}. {dataset}: {avg_time:.2f}s avg ({complexity_level} complexity)\n")

            # Balancer impact analysis
            f.write(f"\nBALANCER RESOURCE IMPACT:\n")
            balancer_impact = {}
            for balancer_name, balancer_exps in resource_data['by_balancer'].items():
                total_time = sum(exp['total_execution_time'] for exp in balancer_exps)
                avg_time = total_time / len(balancer_exps) if balancer_exps else 0
                balancer_impact[balancer_name] = avg_time

            sorted_balancers = sorted(balancer_impact.items(), key=lambda x: x[1])
            for rank, (balancer, avg_time) in enumerate(sorted_balancers, 1):
                efficiency = "Efficient" if avg_time < 15 else "Moderate" if avg_time < 45 else "Resource-intensive"
                f.write(f"  {rank}. {balancer}: {avg_time:.2f}s avg ({efficiency})\n")

            # Resource efficiency recommendations
            f.write(f"\nRESOURCE EFFICIENCY RECOMMENDATIONS:\n")

            # Fastest model
            if resource_data['by_model']:
                fastest_model = min(resource_data['by_model'].items(),
                                    key=lambda x: np.mean(
                                        [r['training_time_mean'] for r in x[1] if r['training_time_mean'] > 0]) if any(
                                        r['training_time_mean'] > 0 for r in x[1]) else float('inf'))
                f.write(f"• Fastest model: {fastest_model[0].upper()}\n")

            # Most efficient balancer
            if sorted_balancers:
                most_efficient_balancer = sorted_balancers[0][0]
                f.write(f"• Most efficient balancer: {most_efficient_balancer}\n")

            # Least complex dataset
            if sorted_datasets:
                least_complex_dataset = sorted_datasets[-1][0]
                f.write(f"• Least resource-intensive dataset: {least_complex_dataset}\n")

            # Resource optimization tips
            f.write(f"\nOPTIMIZATION SUGGESTIONS:\n")

            if total_execution_time > 3600:  # More than 1 hour
                f.write(f"• Consider reducing number of trials or using faster models for long experiments\n")

            if system_info['memory_available_gb'] < 4:
                f.write(f"• Low available memory detected - consider memory-efficient models\n")

            f.write(f"• Monitor resource usage during long experiments\n")
            f.write(f"• Consider parallel processing for independent experiments\n")
            f.write(f"• Use early stopping for hyperparameter optimization when possible\n")

            f.write(f"\nREPORT GENERATED: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
            f.write(f"SESSION: {self.session_dir}\n")

        print(f"  📋 Resource report saved: {report_path}")

# =================== ENHANCED EXPERIMENT RUNNER ===================
def enhance_optuna_integration_in_experiment_runner():
    """EnhancedComprehensiveExperimentRunner'da Optuna entegrasyonunu geliştir"""

    # Orijinal run_single_experiment metodunu sakla
    original_run_single = EnhancedComprehensiveExperimentRunner.run_single_experiment

    def enhanced_run_single_experiment_with_optuna_tracking(self, dataset_id, balancer_id, models):
        """Enhanced single experiment with Optuna parameter tracking"""

        print(f"\n🔧 Running enhanced experiment with Optuna tracking...")

        # Orijinal experiment'i çalıştır
        result = original_run_single(self, dataset_id, balancer_id, models)

        # Optuna study'yi result'a ekle (eğer varsa)
        if hasattr(self, '_current_study') and self._current_study:
            result['optuna_study'] = self._current_study
            result['optuna_trials_count'] = len(self._current_study.trials)
            result['optuna_best_trial'] = self._current_study.best_trial
            result['optuna_best_params'] = self._current_study.best_params

        # Model-specific Optuna parametrelerini organize et
        if 'optuna_study' in result:
            study = result['optuna_study']
            model_specific_params = {}

            for model_name in models:
                model_params = {}
                for param_name, param_value in study.best_params.items():
                    if param_name.startswith(f'{model_name}_'):
                        clean_name = param_name.replace(f'{model_name}_', '')
                        model_params[clean_name] = param_value

                if model_params:
                    model_specific_params[model_name] = model_params

            result['best_params'] = model_specific_params

        return result

    # Metodu değiştir
    EnhancedComprehensiveExperimentRunner.run_single_experiment = enhanced_run_single_experiment_with_optuna_tracking

    print("✅ Optuna integration enhanced in ExperimentRunner")


# Ana metodları EnhancedResultManager'a ekleme
def add_optuna_and_resource_analysis_methods():
    """Optuna fix ve Resource analysis metodlarını EnhancedResultManager'a ekle"""



def integrate_optuna_and_resource_fixes():
    """Tüm Optuna ve Resource fix'lerini entegre et"""

    print("🔧 Integrating Optuna fixes and Resource analysis...")

    # Metodları ekle
    add_optuna_and_resource_analysis_methods()

    # ExperimentRunner'ı güncelle
    enhance_optuna_integration_in_experiment_runner()

    # Ana classifier analysis'i güncelle
    update_create_classifier_comprehensive_analysis_with_optuna_and_resource()

    print("✅ Complete integration finished!")
    print("📊 EnhancedResultManager now includes:")
    print("   • Fixed Optuna parameter extraction and storage")
    print("   • Comprehensive resource usage analysis")
    print("   • Enhanced experiment tracking")


# Updated create_classifier_comprehensive_analysis metodu
def update_create_classifier_comprehensive_analysis_with_optuna_and_resource():
    """create_classifier_comprehensive_analysis metodunu Optuna ve Resource ile güncelle"""

    original_method = EnhancedResultManager.create_classifier_comprehensive_analysis

    def enhanced_create_classifier_comprehensive_analysis_with_optuna_and_resource(self, analyzer_results):
        """Enhanced classifier analysis with fixed Optuna and Resource analysis"""

        print("\n🔬 Creating comprehensive classifier-specific analysis with Optuna fix and Resource analysis...")

        # Orijinal classifier analysis
        original_method(self, analyzer_results)

        # Optuna parameter extraction fix
        print("\n🔧 Fixing Optuna parameter extraction...")
        optuna_data = self.fix_optuna_parameter_extraction(analyzer_results)

        # Resource analysis
        print("\n💾 Creating resource usage analysis...")
        self.create_resource_analysis(analyzer_results)

        print("\n✅ Enhanced classifier analysis completed with Optuna fix and Resource analysis!")

    # Metodu değiştir
    EnhancedResultManager.create_classifier_comprehensive_analysis = enhanced_create_classifier_comprehensive_analysis_with_optuna_and_resource

    print("✅ create_classifier_comprehensive_analysis updated with Optuna fix and Resource analysis")


class EnhancedExperimentRunnerWithOptuna(EnhancedComprehensiveExperimentRunner):
    """Optuna entegrasyonlu gelişmiş experiment runner"""

    def __init__(self, verbose=True, save_results=True):
        super().__init__(verbose, save_results)
        self.result_manager = EnhancedResultManager()
        self.optuna_results = {}

    def run_enhanced_single_experiment_with_optuna(self, dataset_id, balancer_id, models=['svm', 'logistic']):
        """Optuna ile optimize edilmiş tek deney"""

        dataset_name = DataLoaderFactory.get_available_datasets().get(dataset_id, f"Dataset_{dataset_id}")
        balancer_name = DataBalancerFactory.get_available_balancers().get(balancer_id, f"Balancer_{balancer_id}")

        if self.verbose:
            print(f"\n🔬 Enhanced Optuna Experiment: {dataset_name} + {balancer_name}")
            print("-" * 70)

        # Optuna optimizasyonu çalıştır
        optuna_result = None
        if OPTUNA_AVAILABLE:
            try:
                if self.verbose:
                    print("⚙️ Optuna optimizasyonu başlatılıyor...")

                # Dataset yükle
                data_loader = DataLoaderFactory.create_loader(dataset_id)
                X, y = data_loader.load_and_preprocess()

                # Optuna optimizasyonu
                optimizer = OptunaBalancerOptimizer(
                    X, y, balancer_id,
                    n_trials=15, timeout=120, verbose=False
                )

                best_params, best_score = optimizer.optimize()

                # Optuna sonuçlarını kaydet
                self.optuna_results[f"{dataset_name}_{balancer_name}"] = optimizer
                self.result_manager.save_optuna_parameters(balancer_id, optimizer)

                if self.verbose:
                    print(f"✅ Optuna optimizasyonu tamamlandı: {best_score:.4f}")
                    print(f"📋 En iyi parametreler: {best_params}")

            except Exception as e:
                if self.verbose:
                    print(f"⚠️ Optuna optimizasyonu başarısız: {e}")
                best_params = {}

        # Normal deneyimi Optuna parametreleri ile çalıştır
        trial_results = []

        for trial in range(self.multiple_trials_per_experiment):
            try:
                if self.verbose:
                    print(f"  📊 Trial {trial + 1}/{self.multiple_trials_per_experiment}")

                # Konfigürasyon oluştur
                config = MLPipelineConfig()
                config.DATASET_ID = dataset_id
                config.BALANCING_METHOD = balancer_id
                config.MODELS_TO_COMPARE = models
                config.VERBOSE = False
                config.SHOW_PLOTS = False
                config.RANDOM_STATE = 42 + trial

                # Optuna optimizasyonu varsa kullan
                if OPTUNA_AVAILABLE and optuna_result:
                    config.USE_OPTUNA_OPTIMIZATION = True

                # Pipeline çalıştır
                runner = MLPipelineRunner(config)
                start_time = time.time()

                runner.step_1_load_data()
                runner.step_2_feature_selection()
                runner.step_3_data_balancing()
                runner.step_4_model_training()

                execution_time = time.time() - start_time

                # Sonuçları extract et
                if runner.model_comparison and runner.model_comparison.results:
                    trial_result = self._extract_detailed_metrics(runner, trial, execution_time)
                    trial_results.append(trial_result)

                    # Her model için ayrı kayıt
                    for model_name, model_data in runner.model_comparison.results.items():
                        classifier_results = {
                            'dataframe': pd.DataFrame([{
                                'Dataset': dataset_name,
                                'Balancer': balancer_name,
                                'Trial': trial + 1,
                                'Accuracy': model_data['results']['accuracy'],
                                'F1_Score': model_data['results']['f1_score'],
                                'Precision': model_data['results']['precision'],
                                'Recall': model_data['results']['recall'],
                                'Training_Time': model_data['results']['training_time']
                            }]),
                            'best_accuracy': model_data['results']['accuracy'],
                            'best_f1': model_data['results']['f1_score']
                        }

                        self.result_manager.save_classifier_results(model_name, classifier_results)

            except Exception as e:
                if self.verbose:
                    print(f"    ❌ Trial {trial + 1} başarısız: {e}")
                continue

        # Trial sonuçlarını aggregate et
        if trial_results:
            aggregated_result = self._aggregate_trial_results(
                dataset_id, dataset_name, balancer_id, balancer_name, trial_results
            )

            # Optuna bilgilerini ekle
            if optuna_result:
                aggregated_result['optuna_optimization'] = True
                aggregated_result['optuna_best_params'] = best_params
                aggregated_result['optuna_best_score'] = best_score
            else:
                aggregated_result['optuna_optimization'] = False

            self.experiment_summary.append(aggregated_result)

            if self.verbose:
                print(f"  🎯 Final Results:")
                print(
                    f"    F1-Score:  {aggregated_result.get('f1_score_mean', 0):.4f} ± {aggregated_result.get('f1_score_std', 0):.4f}")
                if optuna_result:
                    print(f"    Optuna Score: {best_score:.4f}")

            return aggregated_result
        else:
            if self.verbose:
                print(f"  ❌ Tüm trial'lar başarısız: {dataset_name} + {balancer_name}")
            return None

    def run_comprehensive_experiment(self, dataset_ids=None, balancer_ids=None, models=['svm', 'logistic']):
        """Gelişmiş kapsamlı deney Optuna ile"""

        print("\n" + "=" * 100)
        print("🧪 ENHANCED COMPREHENSIVE EXPERIMENT WITH OPTUNA")
        print("=" * 100)

        if dataset_ids is None:
            dataset_ids = [1, 2, 3, 4, 5, 6, 7]
        if balancer_ids is None:
            balancer_ids = [0, 1, 2, 3, 4, 7, 8, 9]

        print(f"📊 Enhanced Experiment Plan:")
        print(f"   Datasets: {len(dataset_ids)} ({dataset_ids})")
        print(f"   Balancers: {len(balancer_ids)} ({balancer_ids})")
        print(f"   Models: {models}")
        print(f"   Optuna Optimization: {'✅ Enabled' if OPTUNA_AVAILABLE else '❌ Disabled'}")
        print(f"   Result Directory: {self.result_manager.session_dir}")

        experiment_count = 0
        total_experiments = len(dataset_ids) * len(balancer_ids)
        overall_start_time = time.time()

        # Deneyleri çalıştır
        for dataset_id in dataset_ids:
            for balancer_id in balancer_ids:
                experiment_count += 1
                print(f"\n📈 Progress: {experiment_count}/{total_experiments}")

                self.run_enhanced_single_experiment_with_optuna(dataset_id, balancer_id, models)

        total_time = time.time() - overall_start_time

        # İstatistiksel karşılaştırmalar
        self._perform_statistical_comparisons()

        # Sonuçları kaydet ve görselleştir
        self.result_manager.create_combined_visualization(self)
        self.result_manager.generate_general_evaluation(self)

        # Ana rapor
        self.generate_enhanced_comprehensive_report(total_time)

        print(f"\n✅ Tüm sonuçlar kaydedildi: {self.result_manager.session_dir}")

        return self.detailed_results



# Part 7: Main execution fonksiyonunun güncellemesi
import os
import json
import pandas as pd
from datetime import datetime

def run_synthetic_quality_batch(
    dataset_ids,
    balancer_ids,
    out_dir="results_synth_quality",
    random_state=42,
    calculate_mi=False
):
    """
    Runs leakage-free synthetic quality evaluation for all dataset×balancer combinations.
    Saves:
      - CSV summary (one row per combination)
      - JSON detailed (full nested dict per combination)
    """
    os.makedirs(out_dir, exist_ok=True)
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")

    rows = []
    detailed = {}

    for ds in dataset_ids:
        for bal in balancer_ids:
            print("\n" + "="*90)
            print(f"🧪 BATCH QUALITY | Dataset={ds} | Balancer={bal}")
            print("="*90)

            try:
                config = MLPipelineConfig()
                config.DATASET_ID = ds
                config.BALANCING_METHOD = bal
                config.SHOW_PLOTS = False
                config.SAVE_RESULTS = True
                config.VERBOSE = False
                config.RANDOM_STATE = random_state  # varsa
                config.CALCULATE_MI = calculate_mi  # varsa

                runner = MLPipelineRunner(config)

                # ✅ Important: this should return a dict with full results
                results = runner.run_synthetic_quality_only_return_results(
                    random_state=random_state,
                    calculate_mi=calculate_mi
                )

                key = f"ds{ds}_bal{bal}"
                detailed[key] = results

                # Check if there was an error (e.g., no synthetic samples generated)
                if "error" in results:
                    print(f"⚠️  {results.get('message', results['error'])}")
                    rows.append({
                        "dataset_id": ds,
                        "balancer_id": bal,
                        "error": results["error"],
                        "message": results.get("message", "")
                    })
                    print("⚠️  Skipped (no synthetic samples).")
                    continue

                # Flatten a summary row (robust to missing keys)
                util = results.get("utility", {})
                priv = results.get("privacy", {})
                div  = results.get("diversity", {})
                sp   = results.get("spearman", {})
                mi   = results.get("mutual_info", {}) if calculate_mi else {}

                row = {
                    "dataset_id": ds,
                    "balancer_id": bal,
                    "protocol": util.get("protocol", "NA"),
                    "TSTR_quality": util.get("TSTR_quality", "NA"),
                    "TRTS_beneficial": util.get("TRTS_beneficial", "NA"),
                    "TRTS_vs_TRTR_improvement": util.get("TRTS_vs_TRTR_improvement", None),

                    "TRTR_accuracy": util.get("TRTR_accuracy", None),
                    "TRTR_f1": util.get("TRTR_f1", None),
                    "TSTR_accuracy": util.get("TSTR_accuracy", None),
                    "TSTR_f1": util.get("TSTR_f1", None),
                    "TRTS_accuracy": util.get("TRTS_accuracy", None),
                    "TRTS_f1": util.get("TRTS_f1", None),

                    "privacy_risk_percentage": priv.get("privacy_risk_percentage", None),
                    "privacy_quality": priv.get("quality", "NA"),

                    "uniqueness_ratio": div.get("uniqueness_ratio", None),
                    "diversity_quality": div.get("quality", "NA"),

                    "spearman_score": sp.get("preservation_score", None),
                    "spearman_quality": sp.get("quality", "NA"),
                }

                if calculate_mi:
                    row["mi_score"] = mi.get("preservation_score", None)
                    row["mi_quality"] = mi.get("quality", "NA")

                rows.append(row)
                print("✅ Done.")

            except Exception as e:
                print(f"❌ Failed ds={ds}, bal={bal}: {e}")
                rows.append({
                    "dataset_id": ds,
                    "balancer_id": bal,
                    "error": str(e)
                })

    # Save summary CSV
    df = pd.DataFrame(rows)
    csv_path = os.path.join(out_dir, f"synth_quality_summary_{timestamp}Respon.csv")
    df.to_csv(csv_path, index=False)

    # Save detailed JSON (convert numpy arrays to lists first)
    json_path = os.path.join(out_dir, f"synth_quality_detailed_{timestamp}.json")
    with open(json_path, "w", encoding="utf-8") as f:
        detailed_native = convert_numpy_to_native(detailed)
        json.dump(detailed_native, f, ensure_ascii=False, indent=2)

    print("\n" + "="*90)
    print("✅ BATCH SYNTHETIC QUALITY FINISHED")
    print(f"📄 CSV:  {csv_path}")
    print(f"🧾 JSON: {json_path}")
    print("="*90)

    return df, detailed


def analyze_all_datasets_correlations():
    """
    Tüm veri setleri için correlation analizini toplu yap
    main() fonksiyonunun sonuna ekleyebilirsiniz
    """

    print("\n" + "=" * 80)
    print("🔬 COMPREHENSIVE CORRELATION ANALYSIS - ALL DATASETS")
    print("=" * 80)

    from pathlib import Path
    import json

    # Session dizinini bul (en son oluşturulan)
    results_dir = Path("ablation_results")
    if not results_dir.exists():
        print("❌ No results directory found")
        return

    sessions = sorted(results_dir.glob("session_*"), key=lambda x: x.stat().st_mtime)
    if not sessions:
        print("❌ No session directories found")
        return

    latest_session = sessions[-1]
    print(f"📁 Analyzing session: {latest_session.name}")

    # Tüm correlation sonuçlarını topla
    all_results = []

    for corr_dir in latest_session.glob("*/correlation_analysis"):
        # Bu dizindeki tüm PNG dosyalarını say
        png_files = list(corr_dir.glob("*.png"))
        if png_files:
            dataset_name = corr_dir.parent.name
            print(f"   ✓ Found {len(png_files)} correlation analysis for {dataset_name}")

    # Karşılaştırmalı rapor oluştur
    comparison_dir = latest_session / "correlation_comparison"
    comparison_dir.mkdir(exist_ok=True)

    print(f"\n✅ Correlation analysis complete!")
    print(f"📊 Check results in: {latest_session}")
    print("=" * 80)
def main():
    """Main function with enhanced execution modes"""

    print("🚀 ENHANCED ML Pipeline Comprehensive Testing System")
    print("=" * 80)

    print("\nChoose execution mode:")
    print("1. Enhanced Ultimate Analysis (TÜM dataset+balancer+istatistiksel testler)")
    print("2. Balancer Comparison (one dataset, all balancers)")
    print("3. Dataset Comparison (all datasets, one balancer)")
    print("4. Comprehensive Experiment (all datasets, all balancers)")
    print("5. Custom Experiment (select specific combinations)")
    print("6. Quick Demo (synthetic data only)")
    print("7. Quick Enhanced Test (küçük subset with statistical tests)")
    print("8. 🆕 Synthetic Quality Test (single dataset+balancer with enhanced metrics)")  # YENİ

    try:
        choice = input("\nEnter your choice (1-7): ").strip()
    except:
        choice = "1"  # Default to enhanced ultimate

    if choice == "1":
        # Enhanced Ultimate Analysis
        analyzer = run_ultimate_comprehensive_analysis()

    elif choice == "2":
        # Balancer comparison on single dataset
        try:
            dataset_id = int(input("Enter dataset ID (0-7): ") or 2)
        except:
            dataset_id = 2

        # Use enhanced analyzer for detailed metrics
        experimenter = EnhancedComprehensiveExperimentRunner(verbose=True, save_results=True)
        experimenter.run_comprehensive_experiment(
            dataset_ids=[dataset_id],
            balancer_ids=[0, 1, 2, 3, 4,5,6, 7, 8, 9,10],  # All non-GAN balancers
            models=['svm', 'logistic', 'knn']
        )

    elif choice == "3":
        # Dataset comparison with single balancer
        try:
            balancer_id = int(input("Enter balancer ID (0-9): ") or 2)
        except:
            balancer_id = 2

        experimenter = EnhancedComprehensiveExperimentRunner(verbose=True, save_results=True)
        experimenter.run_comprehensive_experiment(
            dataset_ids=[1,2,3,4,5,6,7],
            balancer_ids=[balancer_id],
            models=['svm']
        )

    elif choice == "4":
        # Comprehensive experiment with enhanced features
        print("\n🧪 Starting enhanced comprehensive experiment...")
        print("This will test all combinations with statistical analysis.")
        print("This may take a while (estimated 30-45 minutes).")

        confirm = input("Continue? (y/n): ").lower()
        if confirm.startswith('y') or not confirm:
            experimenter = EnhancedComprehensiveExperimentRunner(verbose=True, save_results=True)
            experimenter.run_comprehensive_experiment(
                dataset_ids=[1, 2, 3, 4, 5, 6, 7],  # All real datasets
                balancer_ids=[0, 1, 2, 3, 4, 7, 8, 9],  # All balancers
                models=['svm', 'logistic', 'knn']
            )
        else:
            print("Experiment cancelled.")

    elif choice == "5":
        # Custom experiment with enhanced features
        print("\n🔧 Enhanced Custom Experiment Configuration")

        try:
            print("Available datasets:", list(DataLoaderFactory.get_available_datasets().keys()))
            dataset_input = input("Enter dataset IDs (comma-separated, e.g., 1,2,3): ")
            dataset_ids = [int(x.strip()) for x in dataset_input.split(',') if x.strip()]

            print("Available balancers:", list(DataBalancerFactory.get_available_balancers().keys()))
            balancer_input = input("Enter balancer IDs (comma-separated, e.g., 0,1,2): ")
            balancer_ids = [int(x.strip()) for x in balancer_input.split(',') if x.strip()]

            models_input = input("Enter models (comma-separated, default: svm,logistic): ") or "svm,logistic"
            models = [x.strip() for x in models_input.split(',')]

            trials_input = input("Enter trials per experiment (default: 5): ") or "5"
            trials = int(trials_input)

        except ValueError:
            print("Invalid input, using defaults...")
            dataset_ids = [2]
            balancer_ids = [0, 1, 2]
            models = ['svm', 'logistic']
            trials = 5

        experimenter = EnhancedComprehensiveExperimentRunner(verbose=True, save_results=True)
        experimenter.multiple_trials_per_experiment = trials
        experimenter.run_comprehensive_experiment(dataset_ids, balancer_ids, models)

    elif choice == "6":
        # Quick demo with basic features
        config = MLPipelineConfig()
        config.DATASET_ID = 0  # Synthetic data
        config.TLBO_ITERATIONS = 20
        config.MODELS_TO_COMPARE = ['svm', 'logistic']
        config.SHOW_PLOTS = True

        runner = MLPipelineRunner(config)
        runner.run_quick_demo()

    elif choice == "7":
        # Quick enhanced test
        print("\n⚡ QUICK ENHANCED TEST")
        print("This runs a small subset with enhanced statistical analysis.")

        experimenter = EnhancedComprehensiveExperimentRunner(verbose=True, save_results=True)
        experimenter.multiple_trials_per_experiment = 3  # Fewer trials for speed

        experimenter.run_comprehensive_experiment(
            dataset_ids=[1, 2, 3],  # WDBC, Diabetes, Stroke
            balancer_ids=[1, 7, 8, 9],  # SMOTE variants
            models=['svm', 'logistic']
        )
    elif choice == "8":
        # 🆕 YENİ: Sadece synthetic quality değerlendirmesi
        print("\n🔬 SYNTHETIC QUALITY EVALUATION MODE")

        try:
            dataset_id = int(input("Enter dataset ID (0-7, default 2): ") or 2)
            balancer_id = int(input("Enter balancer ID (0-10, default 2): ") or 2)
        except:
            dataset_id = 2
            balancer_id = 2

        config = MLPipelineConfig()
        config.DATASET_ID = dataset_id
        config.BALANCING_METHOD = balancer_id
        config.SHOW_PLOTS = False
        config.SAVE_RESULTS = True
        config.VERBOSE = True

        runner = MLPipelineRunner(config)
        runner.run_synthetic_quality_only()

        print(f"\n✅ Synthetic quality evaluation completed!")

    elif choice == "9":
        print("\n🧪 BATCH SYNTHETIC QUALITY MODE")

        # dataset listesi
        try:
            ds_input = input("Dataset IDs (comma or 'all', default all real 1-7): ").strip().lower()
        except:
            ds_input = "all"

        if not ds_input or ds_input == "all":
            dataset_ids = [1, 2, 3, 4, 5, 6, 7]
        else:
            dataset_ids = [int(x.strip()) for x in ds_input.split(",") if x.strip()]

        # balancer listesi
        try:
            bal_input = input("Balancer IDs (comma or 'all', default 0-10): ").strip().lower()
        except:
            bal_input = "all"

        if not bal_input or bal_input == "all":
            balancer_ids = list(range(0, 10))
        else:
            balancer_ids = [int(x.strip()) for x in bal_input.split(",") if x.strip()]

        calculate_mi = (input("Calculate MI? (y/n, default n): ").strip().lower().startswith("y"))

        df, detailed = run_synthetic_quality_batch(
            dataset_ids=dataset_ids,
            balancer_ids=balancer_ids,
            out_dir="results_synth_quality",
            random_state=42,
            calculate_mi=calculate_mi
        )
        analyze_all_datasets_correlations()


        print("\n✅ Batch synthetic quality completed!")


    else:
        print("Invalid choice, running enhanced ultimate analysis...")
        analyzer = run_ultimate_comprehensive_analysis()




    print(f"\n✅ Enhanced Analysis tamamlandı!")


# ComprehensiveSyntheticDataAnalyzer sınıfına eklenecek metodlar
from sklearn.neighbors import NearestNeighbors  # ← EKLENDİ
from sklearn.utils import resample

class FeatureDistributionAnalyzer:
    """Feature-wise distribution comparison and correlation preservation analyzer"""

    def __init__(self, original_data, synthetic_data, feature_names=None):
        self.original_data = original_data
        self.synthetic_data = synthetic_data
        self.feature_names = feature_names or [f'Feature_{i}' for i in range(original_data.shape[1])]

    def analyze_mode_collapse(self, sample_size=2000, rounding_decimals=3, nn_k=5, random_state=42):
        """
        Mode collapse indicators for tabular synthetic data.
        Focus: diversity + local geometry

        Returns:
            dict with:
              - duplicate_rate (approx)
              - unique_ratio (approx)
              - mean_nn_distance_synth
              - mean_nn_distance_orig
              - nn_distance_ratio (synth/orig)
              - variance_ratio_mean (synth_var / orig_var mean)
              - covariance_rank_ratio (rank_synth / rank_orig)
        """

        rng = np.random.RandomState(random_state)

        orig = np.asarray(self.original_data, dtype=float)
        synth = np.asarray(self.synthetic_data, dtype=float)

        # --- (A) Subsample for speed ---
        def _subsample(X):
            if X.shape[0] <= sample_size:
                return X
            idx = rng.choice(X.shape[0], size=sample_size, replace=False)
            return X[idx]

        orig_s = _subsample(orig)
        synth_s = _subsample(synth)

        # --- (B) Approx duplicates / unique ratio (continuous -> rounding) ---
        # If features are scaled, decimals=3 is ok; if not, adjust (e.g., 2-4).
        synth_round = np.round(synth_s, rounding_decimals)
        # unique rows
        uniq_rows = np.unique(synth_round, axis=0)
        unique_ratio = uniq_rows.shape[0] / max(1, synth_round.shape[0])
        duplicate_rate = 1.0 - unique_ratio

        # --- (C) Nearest-neighbor distance (local diversity) ---
        # Compute average distance to k-th neighbor (exclude self)
        def _mean_kth_nn_dist(X, k):
            k_eff = min(k + 1, X.shape[0])  # +1 because self neighbor included
            if k_eff <= 2:
                return np.nan
            nn = NearestNeighbors(n_neighbors=k_eff, algorithm="auto")
            nn.fit(X)
            dists, _ = nn.kneighbors(X, return_distance=True)
            # dists[:,0] is 0 (self). Use the k-th neighbor distance
            kth = min(k, dists.shape[1] - 1)
            return float(np.mean(dists[:, kth]))

        mean_nn_synth = _mean_kth_nn_dist(synth_s, nn_k)
        mean_nn_orig = _mean_kth_nn_dist(orig_s, nn_k)
        nn_ratio = float(mean_nn_synth / (mean_nn_orig + 1e-12)) if np.isfinite(mean_nn_synth) and np.isfinite(
            mean_nn_orig) else np.nan

        # --- (D) Variance collapse (global spread) ---
        orig_var = np.var(orig_s, axis=0)
        synth_var = np.var(synth_s, axis=0)
        var_ratio = synth_var / (orig_var + 1e-12)
        variance_ratio_mean = float(np.mean(var_ratio))

        # --- (E) Covariance rank (dimensional collapse) ---
        # rank of covariance matrix indicates effective dimensionality
        def _cov_rank_ratio(X1, X2):
            c1 = np.cov(X1, rowvar=False)
            c2 = np.cov(X2, rowvar=False)
            r1 = np.linalg.matrix_rank(c1)
            r2 = np.linalg.matrix_rank(c2)
            return float(r2 / max(1, r1)), int(r1), int(r2)

        cov_rank_ratio, cov_rank_orig, cov_rank_synth = _cov_rank_ratio(orig_s, synth_s)

        return {
            "sample_size_used_orig": int(orig_s.shape[0]),
            "sample_size_used_synth": int(synth_s.shape[0]),
            "rounding_decimals": int(rounding_decimals),
            "unique_ratio_approx": float(unique_ratio),
            "duplicate_rate_approx": float(duplicate_rate),
            "mean_kth_nn_distance_synth": float(mean_nn_synth) if np.isfinite(mean_nn_synth) else None,
            "mean_kth_nn_distance_orig": float(mean_nn_orig) if np.isfinite(mean_nn_orig) else None,
            "nn_distance_ratio_synth_over_orig": float(nn_ratio) if np.isfinite(nn_ratio) else None,
            "variance_ratio_mean_synth_over_orig": float(variance_ratio_mean),
            "cov_rank_orig": int(cov_rank_orig),
            "cov_rank_synth": int(cov_rank_synth),
            "cov_rank_ratio_synth_over_orig": float(cov_rank_ratio)
        }

    def create_mode_collapse_visualizations(self, output_dir=None, sample_size=2000, nn_k=5, random_state=42):
        """
        Visualize NN-distance distributions (orig vs synth) to spot collapse.
        """
        rng = np.random.RandomState(random_state)
        orig = np.asarray(self.original_data, dtype=float)
        synth = np.asarray(self.synthetic_data, dtype=float)

        def _subsample(X):
            if X.shape[0] <= sample_size:
                return X
            idx = rng.choice(X.shape[0], size=sample_size, replace=False)
            return X[idx]

        orig_s = _subsample(orig)
        synth_s = _subsample(synth)

        def _kth_nn_dist_all(X, k):
            k_eff = min(k + 1, X.shape[0])
            if k_eff <= 2:
                return None
            nn = NearestNeighbors(n_neighbors=k_eff, algorithm="auto")
            nn.fit(X)
            dists, _ = nn.kneighbors(X, return_distance=True)
            kth = min(k, dists.shape[1] - 1)
            return dists[:, kth]

        d_orig = _kth_nn_dist_all(orig_s, nn_k)
        d_synth = _kth_nn_dist_all(synth_s, nn_k)

        if d_orig is None or d_synth is None:
            return

        plt.figure(figsize=(10, 6))
        plt.hist(d_orig, bins=30, alpha=0.6, label="Original (k-NN dist)", density=True, edgecolor="black")
        plt.hist(d_synth, bins=30, alpha=0.6, label="Synthetic (k-NN dist)", density=True, edgecolor="black")
        plt.title(f"Mode Collapse Check: k={nn_k} NN Distance Distribution", fontweight="bold")
        plt.xlabel("Distance to k-th nearest neighbor")
        plt.ylabel("Density")
        plt.legend()
        plt.grid(True, alpha=0.3)

        if output_dir:
            plt.savefig(f"{output_dir}/mode_collapse_nn_distance.png", dpi=300, bbox_inches="tight")
        plt.show()
    def analyze_feature_distributions(self):
        """Analyze and compare distributions for each feature"""

        distribution_metrics = {}

        for i, feature_name in enumerate(self.feature_names):
            orig_feature = self.original_data[:, i]
            synth_feature = self.synthetic_data[:, i]

            # Statistical tests
            from scipy.stats import ks_2samp, wasserstein_distance

            # Kolmogorov-Smirnov test
            ks_stat, ks_pvalue = ks_2samp(orig_feature, synth_feature)

            # Wasserstein distance (Earth Mover's Distance)
            wasserstein_dist = wasserstein_distance(orig_feature, synth_feature)

            # Statistical moments comparison
            metrics = {
                'feature_name': feature_name,
                'original_mean': np.mean(orig_feature),
                'synthetic_mean': np.mean(synth_feature),
                'original_std': np.std(orig_feature),
                'synthetic_std': np.std(synth_feature),
                'original_skew': stats.skew(orig_feature),
                'synthetic_skew': stats.skew(synth_feature),
                'original_kurtosis': stats.kurtosis(orig_feature),
                'synthetic_kurtosis': stats.kurtosis(synth_feature),
                'ks_statistic': ks_stat,
                'ks_pvalue': ks_pvalue,
                'wasserstein_distance': wasserstein_dist,
                'mean_absolute_error': np.abs(np.mean(orig_feature) - np.mean(synth_feature)),
                'std_absolute_error': np.abs(np.std(orig_feature) - np.std(synth_feature))
            }

            distribution_metrics[feature_name] = metrics

        return distribution_metrics

    def create_feature_distribution_visualizations(self, output_dir=None, show_plots=False):
        """
        Robust feature distribution visualizations.
        - Works with np arrays / DataFrames
        - Handles 1D inputs
        - Auto-fixes feature_names length mismatch
        - If show_plots=False, it won't call plt.show() (safe for servers)
        """

        import numpy as np
        import matplotlib.pyplot as plt
        from scipy import stats

        # ---------- 0) Ensure numpy arrays ----------
        orig = self.original_data
        synth = self.synthetic_data

        if orig is None or synth is None:
            raise ValueError("original_data or synthetic_data is None. Provide arrays before plotting.")

        # DataFrame -> numpy
        try:
            import pandas as pd
            if isinstance(orig, pd.DataFrame):
                orig = orig.values
            if isinstance(synth, pd.DataFrame):
                synth = synth.values
        except Exception:
            pass

        orig = np.asarray(orig)
        synth = np.asarray(synth)

        # 1D -> 2D
        if orig.ndim == 1:
            orig = orig.reshape(-1, 1)
        if synth.ndim == 1:
            synth = synth.reshape(-1, 1)

        if orig.ndim != 2 or synth.ndim != 2:
            raise ValueError(f"Data must be 2D. Got orig={orig.ndim}D, synth={synth.ndim}D")

        # Feature count match
        if orig.shape[1] != synth.shape[1]:
            raise ValueError(f"Feature mismatch: orig={orig.shape[1]} vs synth={synth.shape[1]}")

        n_features = orig.shape[1]

        # Fix feature names
        if self.feature_names is None or len(self.feature_names) == 0:
            feature_names = [f"Feature_{i}" for i in range(n_features)]
        else:
            feature_names = list(self.feature_names)
            if len(feature_names) != n_features:
                feature_names = [f"Feature_{i}" for i in range(n_features)]

        # Update back
        self.original_data = orig
        self.synthetic_data = synth
        self.feature_names = feature_names

        # Helper: safe save
        def _save(fig, name):
            if output_dir:
                import os
                os.makedirs(output_dir, exist_ok=True)
                fig.savefig(f"{output_dir}/{name}", dpi=300, bbox_inches="tight", facecolor="white")

        # Layout
        n_cols = min(4, n_features)
        n_rows = int(np.ceil(n_features / n_cols))

        # ==========================
        # 1) Histogram Comparisons
        # ==========================
        fig, axes = plt.subplots(n_rows, n_cols, figsize=(5 * n_cols, 4 * n_rows))
        axes = np.array(axes).flatten() if n_features > 1 else np.array([axes])

        for i in range(len(axes)):
            ax = axes[i]
            if i >= n_features:
                ax.axis("off")
                continue

            of = orig[:, i]
            sf = synth[:, i]

            # Drop nan/inf
            of = of[np.isfinite(of)]
            sf = sf[np.isfinite(sf)]

            if len(of) == 0 or len(sf) == 0:
                ax.text(0.5, 0.5, "Empty / non-finite data", ha="center", va="center")
                ax.axis("off")
                continue

            ax.hist(of, bins=30, alpha=0.6, label="Original", density=True, edgecolor="black")
            ax.hist(sf, bins=30, alpha=0.6, label="Synthetic", density=True, edgecolor="black")

            ax.set_title(f"{feature_names[i]}\nDistribution Comparison", fontweight="bold")
            ax.set_xlabel("Value")
            ax.set_ylabel("Density")
            ax.legend()
            ax.grid(True, alpha=0.3)

        plt.suptitle("FEATURE-WISE DISTRIBUTION COMPARISON", fontsize=16, fontweight="bold")
        plt.tight_layout()
        _save(fig, "feature_distribution_histograms.png")
        if show_plots:
            plt.show()
        plt.close(fig)

        # ==========================
        # 2) Q-Q Plots (robust)
        # ==========================
        fig, axes = plt.subplots(n_rows, n_cols, figsize=(5 * n_cols, 4 * n_rows))
        axes = np.array(axes).flatten() if n_features > 1 else np.array([axes])

        for i in range(len(axes)):
            ax = axes[i]
            if i >= n_features:
                ax.axis("off")
                continue

            of = orig[:, i]
            sf = synth[:, i]
            of = of[np.isfinite(of)]
            sf = sf[np.isfinite(sf)]

            if len(of) < 5 or len(sf) < 5:
                ax.text(0.5, 0.5, "Not enough data", ha="center", va="center")
                ax.axis("off")
                continue

            # Quantile matching
            q = np.linspace(0.01, 0.99, 100)
            oq = np.quantile(of, q)
            sq = np.quantile(sf, q)

            ax.scatter(oq, sq, alpha=0.6, s=20)

            mn = min(oq.min(), sq.min())
            mx = max(oq.max(), sq.max())
            ax.plot([mn, mx], [mn, mx], "r--", linewidth=2, label="Perfect Match")

            ax.set_title(f"{feature_names[i]}\nQ-Q Plot", fontweight="bold")
            ax.set_xlabel("Original Quantiles")
            ax.set_ylabel("Synthetic Quantiles")
            ax.legend()
            ax.grid(True, alpha=0.3)

        plt.suptitle("FEATURE-WISE Q-Q PLOTS", fontsize=16, fontweight="bold")
        plt.tight_layout()
        _save(fig, "feature_qq_plots.png")
        if show_plots:
            plt.show()
        plt.close(fig)

        # ==========================
        # 3) Statistical Moments
        # ==========================
        fig, axes = plt.subplots(2, 2, figsize=(16, 12))
        moments = ["mean", "std", "skew", "kurtosis"]
        labels = ["Mean", "Std Dev", "Skewness", "Kurtosis"]

        for idx_m, (m, lab) in enumerate(zip(moments, labels)):
            ax = axes[idx_m // 2, idx_m % 2]

            orig_vals = []
            synth_vals = []

            for i in range(n_features):
                of = orig[:, i]
                sf = synth[:, i]
                of = of[np.isfinite(of)]
                sf = sf[np.isfinite(sf)]

                if len(of) == 0 or len(sf) == 0:
                    orig_vals.append(np.nan)
                    synth_vals.append(np.nan)
                    continue

                if m == "mean":
                    orig_vals.append(np.mean(of))
                    synth_vals.append(np.mean(sf))
                elif m == "std":
                    orig_vals.append(np.std(of))
                    synth_vals.append(np.std(sf))
                elif m == "skew":
                    orig_vals.append(stats.skew(of))
                    synth_vals.append(stats.skew(sf))
                elif m == "kurtosis":
                    orig_vals.append(stats.kurtosis(of))
                    synth_vals.append(stats.kurtosis(sf))

            x = np.arange(n_features)
            width = 0.35

            ax.bar(x - width / 2, orig_vals, width, label="Original", alpha=0.7)
            ax.bar(x + width / 2, synth_vals, width, label="Synthetic", alpha=0.7)

            ax.set_title(f"{lab} Comparison", fontweight="bold")
            ax.set_xlabel("Features")
            ax.set_ylabel(lab)
            ax.set_xticks(x)
            ax.set_xticklabels([f"F{i}" for i in range(n_features)], rotation=45)
            ax.legend()
            ax.grid(True, alpha=0.3)

        plt.suptitle("STATISTICAL MOMENTS COMPARISON", fontsize=16, fontweight="bold")
        plt.tight_layout()
        _save(fig, "statistical_moments_comparison.png")
        if show_plots:
            plt.show()
        plt.close(fig)

    def analyze_correlation_preservation(self):
        """Analyze how well pairwise correlations are preserved"""

        # Compute correlation matrices
        orig_corr = np.corrcoef(self.original_data.T)
        synth_corr = np.corrcoef(self.synthetic_data.T)

        # Metrics for correlation preservation
        correlation_metrics = {
            'original_correlation_matrix': orig_corr,
            'synthetic_correlation_matrix': synth_corr,
            'correlation_difference_matrix': orig_corr - synth_corr,
            'mean_absolute_correlation_error': np.mean(np.abs(orig_corr - synth_corr)),
            'max_absolute_correlation_error': np.max(np.abs(orig_corr - synth_corr)),
            'correlation_preservation_score': 1 - np.mean(np.abs(orig_corr - synth_corr)),
            'frobenius_norm_difference': np.linalg.norm(orig_corr - synth_corr, 'fro')
        }

        # Pairwise correlation analysis
        n_features = len(self.feature_names)
        pairwise_comparisons = []

        for i in range(n_features):
            for j in range(i + 1, n_features):
                comparison = {
                    'feature_1': self.feature_names[i],
                    'feature_2': self.feature_names[j],
                    'original_correlation': orig_corr[i, j],
                    'synthetic_correlation': synth_corr[i, j],
                    'absolute_difference': abs(orig_corr[i, j] - synth_corr[i, j]),
                    'relative_difference': abs(orig_corr[i, j] - synth_corr[i, j]) / (abs(orig_corr[i, j]) + 1e-10),
                    'correlation_preserved': abs(orig_corr[i, j] - synth_corr[i, j]) < 0.1
                }
                pairwise_comparisons.append(comparison)

        correlation_metrics['pairwise_comparisons'] = pairwise_comparisons
        correlation_metrics['preservation_rate'] = np.mean([c['correlation_preserved'] for c in pairwise_comparisons])

        return correlation_metrics

    def create_correlation_preservation_visualizations(self, correlation_metrics, output_dir=None):
        """Create visualizations for correlation preservation analysis"""

        fig = plt.figure(figsize=(20, 16))

        # 1. Original Correlation Matrix
        ax1 = plt.subplot(3, 3, 1)
        sns.heatmap(correlation_metrics['original_correlation_matrix'],
                    annot=True, fmt='.2f', cmap='RdBu_r', center=0,
                    xticklabels=[f'F{i}' for i in range(len(self.feature_names))],
                    yticklabels=[f'F{i}' for i in range(len(self.feature_names))],
                    ax=ax1, cbar_kws={'label': 'Correlation'})
        ax1.set_title('Original Correlation Matrix', fontweight='bold')

        # 2. Synthetic Correlation Matrix
        ax2 = plt.subplot(3, 3, 2)
        sns.heatmap(correlation_metrics['synthetic_correlation_matrix'],
                    annot=True, fmt='.2f', cmap='RdBu_r', center=0,
                    xticklabels=[f'F{i}' for i in range(len(self.feature_names))],
                    yticklabels=[f'F{i}' for i in range(len(self.feature_names))],
                    ax=ax2, cbar_kws={'label': 'Correlation'})
        ax2.set_title('Synthetic Correlation Matrix', fontweight='bold')

        # 3. Difference Matrix
        ax3 = plt.subplot(3, 3, 3)
        sns.heatmap(correlation_metrics['correlation_difference_matrix'],
                    annot=True, fmt='.2f', cmap='RdYlGn_r', center=0,
                    xticklabels=[f'F{i}' for i in range(len(self.feature_names))],
                    yticklabels=[f'F{i}' for i in range(len(self.feature_names))],
                    ax=ax3, cbar_kws={'label': 'Difference'})
        ax3.set_title('Correlation Difference Matrix\n(Original - Synthetic)', fontweight='bold')

        # 4. Scatter: Original vs Synthetic Correlations
        ax4 = plt.subplot(3, 3, 4)

        # Extract upper triangle correlations (excluding diagonal)
        n_features = len(self.feature_names)
        orig_corr_vals = []
        synth_corr_vals = []

        for i in range(n_features):
            for j in range(i + 1, n_features):
                orig_corr_vals.append(correlation_metrics['original_correlation_matrix'][i, j])
                synth_corr_vals.append(correlation_metrics['synthetic_correlation_matrix'][i, j])

        ax4.scatter(orig_corr_vals, synth_corr_vals, alpha=0.6, s=50)
        ax4.plot([-1, 1], [-1, 1], 'r--', linewidth=2, label='Perfect Preservation')
        ax4.set_xlabel('Original Correlation')
        ax4.set_ylabel('Synthetic Correlation')
        ax4.set_title('Correlation Preservation Scatter', fontweight='bold')
        ax4.legend()
        ax4.grid(True, alpha=0.3)

        # Calculate R²
        r2 = np.corrcoef(orig_corr_vals, synth_corr_vals)[0, 1] ** 2
        ax4.text(0.05, 0.95, f'R² = {r2:.4f}',
                 transform=ax4.transAxes, fontsize=12, fontweight='bold',
                 bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.8))

        # 5. Error Distribution
        ax5 = plt.subplot(3, 3, 5)
        errors = [abs(o - s) for o, s in zip(orig_corr_vals, synth_corr_vals)]
        ax5.hist(errors, bins=20, alpha=0.7, color='orange', edgecolor='black')
        ax5.axvline(np.mean(errors), color='red', linestyle='--',
                    linewidth=2, label=f'Mean Error: {np.mean(errors):.4f}')
        ax5.set_xlabel('Absolute Correlation Error')
        ax5.set_ylabel('Frequency')
        ax5.set_title('Correlation Error Distribution', fontweight='bold')
        ax5.legend()
        ax5.grid(True, alpha=0.3)

        # 6. Pairwise Comparison Bar Chart
        ax6 = plt.subplot(3, 3, 6)

        # Get top 10 worst preserved correlations
        pairwise = sorted(correlation_metrics['pairwise_comparisons'],
                          key=lambda x: x['absolute_difference'], reverse=True)[:10]

        pair_labels = [f"{p['feature_1'][:5]}-{p['feature_2'][:5]}" for p in pairwise]
        orig_values = [p['original_correlation'] for p in pairwise]
        synth_values = [p['synthetic_correlation'] for p in pairwise]

        x_pos = np.arange(len(pair_labels))
        width = 0.35

        ax6.bar(x_pos - width / 2, orig_values, width, label='Original', alpha=0.7, color='blue')
        ax6.bar(x_pos + width / 2, synth_values, width, label='Synthetic', alpha=0.7, color='red')

        ax6.set_xlabel('Feature Pairs')
        ax6.set_ylabel('Correlation')
        ax6.set_title('Top 10 Worst Preserved Correlations', fontweight='bold')
        ax6.set_xticks(x_pos)
        ax6.set_xticklabels(pair_labels, rotation=45, ha='right')
        ax6.legend()
        ax6.grid(True, alpha=0.3)

        # 7. Correlation Preservation Summary
        ax7 = plt.subplot(3, 3, 7)
        ax7.axis('off')

        summary_text = f"""
CORRELATION PRESERVATION SUMMARY

Overall Metrics:
- Mean Absolute Error: {correlation_metrics['mean_absolute_correlation_error']:.4f}
- Max Absolute Error: {correlation_metrics['max_absolute_correlation_error']:.4f}
- Preservation Score: {correlation_metrics['correlation_preservation_score']:.4f}
- Preservation Rate: {correlation_metrics['preservation_rate'] * 100:.1f}%
- Frobenius Norm Diff: {correlation_metrics['frobenius_norm_difference']:.4f}

Pairwise Analysis:
- Total Pairs: {len(correlation_metrics['pairwise_comparisons'])}
- Well Preserved (<0.1 diff): {sum(1 for p in correlation_metrics['pairwise_comparisons'] if p['absolute_difference'] < 0.1)}
- Moderately Preserved (0.1-0.2): {sum(1 for p in correlation_metrics['pairwise_comparisons'] if 0.1 <= p['absolute_difference'] < 0.2)}
- Poorly Preserved (>0.2): {sum(1 for p in correlation_metrics['pairwise_comparisons'] if p['absolute_difference'] >= 0.2)}

Quality Assessment:
{'✅ Excellent' if correlation_metrics['correlation_preservation_score'] > 0.9 else '⭐ Good' if correlation_metrics['correlation_preservation_score'] > 0.8 else '⚠️ Fair' if correlation_metrics['correlation_preservation_score'] > 0.7 else '❌ Poor'}
        """

        ax7.text(0.1, 0.9, summary_text, transform=ax7.transAxes,
                 fontsize=11, verticalalignment='top', fontfamily='monospace',
                 bbox=dict(boxstyle='round', facecolor='lightblue', alpha=0.8))

        # 8. Feature-wise Correlation Error
        ax8 = plt.subplot(3, 3, 8)

        # Calculate mean correlation error per feature
        feature_errors = {}
        for i, feature in enumerate(self.feature_names):
            errors_for_feature = []
            for j in range(len(self.feature_names)):
                if i != j:
                    orig_corr = correlation_metrics['original_correlation_matrix'][i, j]
                    synth_corr = correlation_metrics['synthetic_correlation_matrix'][i, j]
                    errors_for_feature.append(abs(orig_corr - synth_corr))
            feature_errors[feature] = np.mean(errors_for_feature)

        sorted_features = sorted(feature_errors.items(), key=lambda x: x[1], reverse=True)
        features = [f[0][:8] for f in sorted_features]
        errors = [f[1] for f in sorted_features]

        colors = ['red' if e > 0.15 else 'orange' if e > 0.1 else 'green' for e in errors]

        ax8.barh(range(len(features)), errors, color=colors, alpha=0.7)
        ax8.set_yticks(range(len(features)))
        ax8.set_yticklabels(features)
        ax8.set_xlabel('Mean Correlation Error')
        ax8.set_title('Feature-wise Correlation Error', fontweight='bold')
        ax8.grid(True, alpha=0.3, axis='x')

        # 9. Correlation Strength Preservation
        ax9 = plt.subplot(3, 3, 9)

        # Categorize correlations by strength
        orig_strong = sum(1 for v in orig_corr_vals if abs(v) > 0.5)
        orig_moderate = sum(1 for v in orig_corr_vals if 0.3 < abs(v) <= 0.5)
        orig_weak = sum(1 for v in orig_corr_vals if abs(v) <= 0.3)

        synth_strong = sum(1 for v in synth_corr_vals if abs(v) > 0.5)
        synth_moderate = sum(1 for v in synth_corr_vals if 0.3 < abs(v) <= 0.5)
        synth_weak = sum(1 for v in synth_corr_vals if abs(v) <= 0.3)

        categories = ['Strong\n(>0.5)', 'Moderate\n(0.3-0.5)', 'Weak\n(<0.3)']
        orig_counts = [orig_strong, orig_moderate, orig_weak]
        synth_counts = [synth_strong, synth_moderate, synth_weak]

        x_pos = np.arange(len(categories))
        width = 0.35

        ax9.bar(x_pos - width / 2, orig_counts, width, label='Original', alpha=0.7, color='blue')
        ax9.bar(x_pos + width / 2, synth_counts, width, label='Synthetic', alpha=0.7, color='red')

        ax9.set_xlabel('Correlation Strength Category')
        ax9.set_ylabel('Number of Pairs')
        ax9.set_title('Correlation Strength Distribution', fontweight='bold')
        ax9.set_xticks(x_pos)
        ax9.set_xticklabels(categories)
        ax9.legend()
        ax9.grid(True, alpha=0.3, axis='y')

        plt.suptitle('PAIRWISE CORRELATION PRESERVATION ANALYSIS',
                     fontsize=18, fontweight='bold')
        plt.tight_layout()

        if output_dir:
            plt.savefig(f'{output_dir}/correlation_preservation_analysis.png',
                        dpi=300, bbox_inches='tight')
        plt.show()

# Ana execution için enhanced güncelleme
if __name__ == "__main__":
    # Import gerekli kütüphaneleri kontrol et
    try:
        from scipy.stats import mannwhitneyu, wilcoxon

        print("✅ İstatistiksel test kütüphaneleri yüklendi")
    except ImportError:
        print("⚠️ scipy.stats modülü bulunamadı. İstatistiksel testler çalışmayabilir.")

    # Ana programı çalıştır
    main()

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

