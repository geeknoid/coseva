use coseva::encoding::CsvEncode;

#[derive(CsvEncode)]
enum Row {
    Value(u32),
}
