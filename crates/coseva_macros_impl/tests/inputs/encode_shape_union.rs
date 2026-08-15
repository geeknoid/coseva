use coseva::encoding::CsvEncode;

#[derive(CsvEncode)]
union Row {
    value: u32,
}
