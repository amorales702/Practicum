import pandas as pd
import matplotlib.pyplot as plt



############################################################################################################################################################################################################
# Full Multiyear 

# Load all datasets
topical2023 = pd.read_stata(r'C:\Users\amora\Documents\SchoolWork\Graduate\Practicum\Project\original_datafiles\nsch_2023e_topical.dta')
topical2022 = pd.read_stata(r'C:\Users\amora\Documents\SchoolWork\Graduate\Practicum\Project\original_datafiles\nsch_2022e_topical.dta')
topical2021 = pd.read_stata(r'C:\Users\amora\Documents\SchoolWork\Graduate\Practicum\Project\original_datafiles\nsch_2021e_topical.dta')
topical2020 = pd.read_stata(r'C:\Users\amora\Documents\SchoolWork\Graduate\Practicum\Project\original_datafiles\nsch_2020e_topical.dta')
topical2019 = pd.read_stata(r'C:\Users\amora\Documents\SchoolWork\Graduate\Practicum\Project\original_datafiles\nsch_2019e_topical.dta')
topical2018 = pd.read_stata(r'C:\Users\amora\Documents\SchoolWork\Graduate\Practicum\Project\original_datafiles\nsch_2018e_topical.dta')
topical2017 = pd.read_stata(r'C:\Users\amora\Documents\SchoolWork\Graduate\Practicum\Project\original_datafiles\nsch_2017e_topical.dta')




# Add year indicators
topical2017['survey_year'] = 2017
topical2018['survey_year'] = 2018
topical2019['survey_year'] = 2019
topical2020['survey_year'] = 2020
topical2021['survey_year'] = 2021
topical2022['survey_year'] = 2022
topical2023['survey_year'] = 2023

# Find common columns across all 3
common_cols = set(topical2021.columns) & set(topical2022.columns) & set(topical2023.columns) & set(topical2020.columns) & set(topical2019.columns) & set(topical2018.columns) & set(topical2017.columns)
common_cols = list(common_cols) + ['survey_year']  

# Combine using only shared columns
topical_allyear = pd.concat([
    topical2017
    [common_cols],
    topical2018[common_cols],
    topical2019[common_cols],
    topical2020[common_cols],
    topical2021[common_cols],
    topical2022[common_cols],
    topical2023[common_cols]
], ignore_index=True)

# Preview
print("Combined dataset shape:", topical_allyear.shape)
print("First few rows:")
print(topical_allyear.head())
###############################################################################################################################################################
# Replace NaN with 'Not answered'
topical_allyear['k2q31a_filled'] = topical_allyear['k2q31a'].fillna('Not answered')

# Now value_counts will include 'Not answered' as a normal category
ADHD_counts = topical_allyear['k2q31a_filled'].value_counts()
print(ADHD_counts)

adhd_labels = {
    1: 'Yes',
    2: 'No',
    3: "Don't know",
    4: "Refused",
    'Not answered': 'Not answered'
}

# Apply label mapping
labeled_counts = topical_allyear['k2q31a_filled'].map(adhd_labels).value_counts()
print(labeled_counts)

plt.pie(
    labeled_counts,
    autopct='%1.1f%%',
    startangle=25,     
    pctdistance=1.15
)

plt.axis('equal')
plt.title('ADHD Diagnosis Distribution (k2q31a)')
plt.legend(labels=labeled_counts.index, title='Diagnosis', loc='best')
plt.tight_layout()
plt.show()

#######################################################################################################################
#k2q31c is the column for severity 
#Bar Graph
ADHD_data_all = topical_allyear[topical_allyear['k2q31a'] == 1]
ADHD_data_all['k2q31c_filled'] = topical_allyear['k2q31c'].fillna('Not answered')


severity_labels = {
    1: 'Mild',
    2: 'Moderate',
    3: "Severe",
    'Not answered': 'Not answered'
}


labeled_counts = ADHD_data_all['k2q31c_filled'].map(severity_labels).value_counts()
print(labeled_counts)

# Plot
labeled_counts.plot(kind='bar', color='skyblue', edgecolor='black')
plt.xlabel('ADHD Severity Response')
plt.ylabel('Number of Respondents')
plt.title('Distribution of ADHD Severity (k2q31c)')
plt.xticks(rotation=30)
plt.tight_layout()
plt.show()

###############################################################################################################################

# Count rows per survey year in each DataFrame
topical_counts = topical_allyear['year'].value_counts().sort_index()
adhd_counts = ADHD_data_all['year'].value_counts().sort_index()

# Combine into one DataFrame for plotting
counts_df = pd.DataFrame({
    'All Surveys': topical_counts,
    'ADHD Data': adhd_counts
})

# Plot as a line graph
counts_df.plot(marker='o')
plt.xlabel('Survey Year')
plt.ylabel('Number of Records')
plt.title('Surveys per Year')
plt.legend(title='Dataset')
plt.grid(True)
plt.tight_layout()
plt.show()

##############################################################################################################################

len(topical_allyear)
len(ADHD_data_all)
