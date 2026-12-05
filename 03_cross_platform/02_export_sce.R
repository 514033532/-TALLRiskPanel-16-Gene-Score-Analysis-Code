# SCPCP000003 export v2: map rowData symbol -> rows
suppressMessages(library(SingleCellExperiment))
obj <- readRDS("SCPCP000003_merged.rds")
cat("dims:", dim(obj), "\n")
rd <- as.data.frame(rowData(obj))
cat("rowData cols:", paste(colnames(rd), collapse=" | "), "\n")
symcol <- grep("symbol", colnames(rd), ignore.case=TRUE, value=TRUE)[1]
cat("symbol col:", symcol, "\n")
genes <- c("CD34","LAT2","HSH2D","TPM4","ERG","CDK6","P2RX1","SSBP2","DAPK1",
           "SYNE2","FYB1","SAMHD1","SLFN5","IL10RA","ETS1","THEMIS",
           "CD3D","CD3E","CD7","CD2","CD5","CD19","MS4A1","LYZ","NKG7","GNLY","PRF1","KLRD1")
sym2row <- setNames(rownames(rd), rd[[symcol]])
have <- intersect(genes, names(sym2row))
cat("genes found:", length(have), "/", length(genes), " missing:", setdiff(genes, names(sym2row)), "\n")
cnt <- assay(obj, "counts")
mat <- as.matrix(cnt[sym2row[have], , drop = FALSE])
rownames(mat) <- have
cd <- as.data.frame(colData(obj))
keepcols <- c("sample_id","diagnosis","subdiagnosis","disease_timing","tissue_location",
              "participant_id","consensus_celltype_annotation","singler_celltype_annotation")
keepcols <- intersect(keepcols, colnames(cd))
meta_out <- cd[, keepcols, drop = FALSE]
meta_out$cell <- rownames(cd)
mat_t <- as.data.frame(t(mat))
mat_t$cell <- rownames(mat_t)
out <- merge(meta_out, mat_t, by = "cell")
write.csv(out, "scpcp_panel_export.csv", row.names = FALSE)
cat("saved rows:", nrow(out), " cols:", ncol(out), "\n")
