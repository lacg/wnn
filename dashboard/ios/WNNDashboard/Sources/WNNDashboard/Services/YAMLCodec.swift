// YAMLCodec - the ONE wire codec of the app (WNN-13, NO JSON — YAML ONLY)
//
// Our dashboard API and WebSocket speak YAML both ways (application/yaml).
// Every response, request body, WS frame and embedded document string
// (e.g. Genome.tiers_json) goes through here. Legacy JSON text is a subset of
// YAML, so rows the DB migration has not converted yet still decode.
// Dates stay Strings in the models (parsed by DateFormatters), exactly as the
// default JSONDecoder strategy left them.

import Foundation
import Yams

public enum YAMLCodec {
    public static let contentType = "application/yaml"

    public static func decode<T: Decodable>(_ type: T.Type, from data: Data) throws -> T {
        try YAMLDecoder().decode(type, from: data)
    }

    public static func decode<T: Decodable>(_ type: T.Type, from text: String) throws -> T {
        try YAMLDecoder().decode(type, from: text)
    }

    public static func encode<T: Encodable>(_ value: T) throws -> Data {
        Data(try YAMLEncoder().encode(value).utf8)
    }
}
