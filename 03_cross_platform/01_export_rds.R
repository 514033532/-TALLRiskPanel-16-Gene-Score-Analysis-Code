# SCPCP000003: export minimal data for panel scoring (16 genes + markers + metadata)
suppressMessages(library(Seurat))
obj <- readRDS("SCPCP000003_merged.rds")
cat("class:", class(obj), "\n")
cat("dims:", dim(obj), "\n")
md <- obj@meta.data
cat("meta cols:", paste(colnames(md), collapse=" | "), "\n")
# identify sample/diagnosis/celltype columns
cat("sample-ish:", paste(grep("sample", colnames(md), value=TRUE), collapse=" | "), "\n")
cat("diag-ish:", paste(grep("diagnos|subdiagnos", colnames(md), value=TRUE), collapse=" | "), "\n")
cat("celltype-ish:", paste(grep("celltype|cell_type|annotation", colnames(md), value=TRUE), collapse=" | "), "\n")

genes <- c("CD34","LAT2","HSH2D","TPM4","ERG","CDK6","P2RX1","SSBP2","DAPK1",
           "SYNE2","FYB1","SAMHD1","SLFN5","IL10RA","ETS1","THEMIS",
           "CD3D","CD3E","CD7","CD2","CD5","CD19","MS4A1","LYZ","NKG7","GNLY","PRF1","KLRD1")
# find assay counts
DefaultAssay(obj) <- "RNA" %||% DefaultAssay(obj)
cnt <- GetAssayData(obj, slot="counts")
rn <- rownames(cnt)
have <- intersect(genes, rn)
cat("genes found:", length(have), "/", length(genes), "\n")
cat("missing:", setdiff(genes, rn), "\n")
mat <- as.matrix(cnt[have, , drop=FALSE])
# meta columns to keep
keepcols <- c()
for (cand in c("scpca_sample_id","sample_id","orig.ident","diagnosis","subdiagnosis","celltype","celltypes","annotation","disease_timing","tissue_location","participant_id")) {
  if (cand %in% colnames(md)) keepcols <- c(keepcols, cand)
}
meta_out <- md[, keepcols, drop=FALSE]
meta_out$cell <- rownames(md)
mat_t <- as.data.frame(t(mat))
mat_t$cell <- rownames(mat_t)
out <- merge(meta_out, mat_t, by="cell")
write.csv(out, "scpcp_panel_export.csv", row.names=FALSE)
cat("saved rows:", nrow(out), "\n")
