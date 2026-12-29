
# -------------------- DATA PRE-PROCESSING  -------------------- #
# ---
#  title: "Repairs | NLP 2026, CogSci @AU"
#  author: "Group members: Anne Skamris Holm, Frederikke Lykke Korreborg, Nanna Klitgaard Damgaard"
#  date: "Fall 2026"
# ---

# Loading packages
if (!requireNamespace("pacman", quietly = TRUE)) install.packages("pacman")
pacman::p_load(dplyr, tidyverse)

# Loading the data
if (basename(getwd()) != "src") setwd("NFA/src")
df_original = read.csv("../data/full_dataset.csv")%>% 
  rowid_to_column("row_id") # adding a unique row_id so that every processed utterance can be traced back to its source row

# -------------------- Data Cleaning -------------------- #

# Defining vectors used for merging duplicate lines due to several annotators
annotator_priority <- c("Jessica", "Gaia", "Lotta") # preference order
dup_key <- c("Utterance", "Speaker", "group", "visit", "child_id", "Line")  # what makes rows duplicates

# Initial pre-processing, filtering, and handling duplicates due to several annotators
df_dedup <- df_original %>%
  mutate( # renaming and defining classes
    row_id = as.numeric(row_id),
    line = as.numeric(Line),
    child_id = as.factor(child_id),
    group = as.factor(diagnosis),
    repair_order = as.factor(Turn),
    speaker = as.factor(Speaker),
    utterance = as.character(Utterance),
    annotator = as.factor(annotator),
    visit = as.factor(visit),
    init_type = as.factor(init_type)
  )%>%
  filter(
    speaker %in% c("CHI", "MOT"), #selecting only CHI and MOT as speakers
  )%>%
  mutate(
    # removing labels for other types of repairs, e.g. T-3, T-2, T+2 & T+3
    repair_order = if_else(repair_order %in% c("T0", "T-1", "T+1"), repair_order, NA),
    is_dup = as.character(duplicate_coding) %in% "TRUE" # creating column for identifying duplicates
  ) %>%
  group_by(across(all_of(dup_key)), is_dup) %>% # grouping duplicates
  mutate(rank = match(as.character(annotator), annotator_priority)) %>% # specifying priority order for duplicates
  filter(!is_dup | rank == min(rank, na.rm = TRUE)) %>%    # keep duplicated depending on annotator
  ungroup()%>%
  select(row_id, line, child_id, group, visit, speaker, utterance, repair_order, init_type, annotator, duplicate_coding)

# Merging duplicate lines due to excel formatting of repair_order
df <- df_dedup %>%
  group_by(across(-c(row_id, repair_order, init_type, annotator))) %>% # grouping across duplicates
  summarise(
    init_type = paste(sort(init_type), collapse = " or "), # merging initiation types with "or"
    repair_order = paste(sort(repair_order), collapse = " & "), # merging repair_order with "&"
    row_id = min(row_id), # selecting minimum row_id to carry forward
    .groups = "drop"
  )%>%
  mutate(
    repair_order = as.factor(na_if(repair_order, "")), # making sure repair_order is in the right format   
    init_type = na_if(init_type, "") # making sure initiation type is in the right format   
  )%>%
  select(row_id, line, child_id, group, visit, speaker, utterance, repair_order, init_type)%>%
  arrange(row_id)

# Fixing annotating mistakes at row 6799 and 6800 
df_fixed <- df %>%
  filter(row_id != 6800) %>%
  mutate(
    repair_order = if_else(row_id == 6799, "T-1", repair_order),
    utterance = if_else(row_id == 6799,
                        "That's xxx and those are the babies", utterance)
  )

# Creating binary column with whether or not there is a repair
df_fixed <- df_fixed %>%
  mutate(
    repair_or_not = if_else(str_detect(repair_order, fixed("T0")), 1, 0, missing = 0)
  )


# -------------------- Data Pre-processing -------------------- #

# Adjusting utterances to fit the desired encoder input-format
df_filtered <- df_fixed %>%
  mutate(
    utterance = str_replace_all(utterance, "\\*[^*]*\\*", " gesture "),   # change actions to "gesture"
    utterance = str_replace_all(utterance, "_", " "),       # underscore changed to space
    utterance = str_replace_all(utterance, fixed("+"), " "),       # plus changed to space
    utterance = str_remove_all(utterance, "[^\\w\\s'’]"),     # removes all other special characters
    utterance = str_squish(utterance),                      # collapses several whitespace to one
    utterance = na_if(utterance, "")                        # if empty, then put NA
  )%>%
  filter(
    !is.na(utterance) #removes all NA's --> removing the NA that was already there by load time
  )

# Creating function for context windows

## function to define what should be included in the contextual window
window_text <- function(x, h, sep) {
  x <- as.character(x)
  n <- length(x)
  purrr::map_chr(seq_along(x), function(i) {
    w <- x[max(1, i - h):min(n, i + h)]
    paste(w[!is.na(w)], collapse = sep)
  })
}

## function that creates an extra column with the content of the contextual window
add_context <- function(df, k, group_cols, text_col, sep) {
  stopifnot(k >= 1, k %% 2 == 1)
  h <- (k - 1) / 2
  
  df %>%
    group_by(across(all_of(group_cols))) %>%
    mutate(context = window_text(.data[[text_col]], h, sep)) %>%
    ungroup()
}

# Creating context windows

## Settings
context_window <- 3                        # rows per window (must be odd)
group_cols     <- c("child_id", "visit")   # windows never cross these groups
text_col       <- "utterance"              # column whose text is chunked together
sep            <- " "                      # what goes between the utterances

## Creating the context windows
df_context <- df_filtered %>%
  arrange(row_id) %>% # making sure they're in the right order
  add_context(k = context_window, group_cols = group_cols, #uses add_context and window_text functions to create column 'context'
              text_col = text_col, sep = sep)%>%
  relocate(context, .after = utterance) # put the new column 'context' right after 'utterance'


# ----------- Splitting the data into groups and train/test sets ------------ #

#Splitting ASD and TD
df_td  <- df_context %>%
  filter(group == "TD")

df_asd  <- df_context %>%
  filter(group == "ASD")


# Splitting TD into train and test set
set.seed(1983)   # makes the random split reproducible

# Making the dataset ready to be split without splitting whole visits
df_td_split <- df_td %>%
  group_by(child_id, visit) %>% # finding each independent conversation
  mutate(conversation = cur_group_id()) %>% # Assignes a number to each independent conversation
  ungroup() #Making sure its not treated as groups for the next steps

# defining which conversations to put in the test dataset
conv_ids <- unique(df_td_split$conversation) # Finding how many conversations there are
n_test   <- round(0.2 * length(conv_ids)) # Fining out how many conversations makes up 20%
test_ids <- conv_ids[sample.int(length(conv_ids), n_test)] # Assigning which conversations to use for test

# Creating and saving TD test 
df_td_test <- df_td_split %>%
  filter(conversation %in% test_ids)

df_td_test %>%
  select(row_id, child_id, visit, line, speaker, utterance, context, repair_or_not, init_type)%>%
  write_csv("../data/td_test.csv")

# Creating and saving TD train
df_td_train <- df_td_split %>%
  filter(!conversation %in% test_ids)

df_td_train %>%
  select(row_id, child_id, visit, line, speaker, utterance, context, repair_or_not, init_type)%>%
  write_csv("../data/td_train.csv")
  

# Splitting ASD into train and test set
  
# Making the dataset ready to be split without splitting whole visits
df_asd_split <- df_asd %>%
  group_by(child_id, visit) %>% # finding each independent conversation
  mutate(conversation = cur_group_id()) %>% # Assignes a number to each independent conversation
  ungroup() #Making sure its not treated as groups for the next steps

# defining which conversations to put in the test dataset
conv_ids <- unique(df_asd_split$conversation) # Finding how many conversations there are
n_test   <- round(0.2 * length(conv_ids)) # Fining out how many conversations makes up 20%
test_ids <- conv_ids[sample.int(length(conv_ids), n_test)] # Assigning which conversations to use for test (20% in random)

# Creating and saving ASD test
df_asd_test <- df_asd_split %>%
  filter(conversation %in% test_ids)

df_asd_test %>%
  select(row_id, child_id, visit, line, speaker, utterance, context, repair_or_not, init_type) %>%
  write_csv("../data/asd_test.csv")

# Creating and saving ASD train
df_asd_train <- df_asd_split %>%
  filter(!conversation %in% test_ids)

df_asd_train %>%
  select(row_id, child_id, visit, line, speaker, utterance, context, repair_or_not, init_type) %>%
  write_csv("../data/asd_train.csv")
