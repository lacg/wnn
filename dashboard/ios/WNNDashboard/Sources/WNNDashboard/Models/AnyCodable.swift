// AnyCodable wrapper for handling dynamic YAML values
//
// Scalars resolve per the YAML 1.2 core schema (YAMLCoreScalar below), the same
// rules serde_norway (server) and js-yaml CORE_SCHEMA (web) use: a QUOTED scalar
// is always a String; plain true/false only are Bool (not yes/on); plain ints are
// decimal only (no 0x / 0o / sexagesimal); floats include .inf / .nan.

import Foundation
import Yams

public struct AnyCodable: Codable, Equatable, Hashable {
    public let value: Any

    public init(_ value: Any) { self.value = value }

    public init(from decoder: Decoder) throws {
        let container = try decoder.singleValueContainer()
        if let scalar = try? container.decode(YAMLCoreScalar.self) { value = scalar.value }
        else if let a = try? container.decode([AnyCodable].self) { value = a.map { $0.value } }
        else if let d = try? container.decode([String: AnyCodable].self) { value = d.mapValues { $0.value } }
        else { throw DecodingError.dataCorruptedError(in: container, debugDescription: "Unable to decode") }
    }

    public func encode(to encoder: Encoder) throws {
        var container = encoder.singleValueContainer()
        switch value {
        case is NSNull: try container.encodeNil()
        case let b as Bool: try container.encode(b)
        case let i as Int: try container.encode(i)
        case let d as Double: try container.encode(d)
        case let s as String: try container.encode(s)
        case let a as [Any]: try container.encode(a.map { AnyCodable($0) })
        case let d as [String: Any]: try container.encode(d.mapValues { AnyCodable($0) })
        default: throw EncodingError.invalidValue(value, .init(codingPath: [], debugDescription: "Unable to encode"))
        }
    }

    public static func == (lhs: AnyCodable, rhs: AnyCodable) -> Bool {
        switch (lhs.value, rhs.value) {
        case is (NSNull, NSNull): return true
        case let (l as Bool, r as Bool): return l == r
        case let (l as Int, r as Int): return l == r
        case let (l as Double, r as Double): return l == r
        case let (l as String, r as String): return l == r
        default: return false
        }
    }

    public func hash(into hasher: inout Hasher) {
        switch value {
        case is NSNull: hasher.combine(0)
        case let b as Bool: hasher.combine(b)
        case let i as Int: hasher.combine(i)
        case let d as Double: hasher.combine(d)
        case let s as String: hasher.combine(s)
        default: hasher.combine(1)
        }
    }

    public var stringValue: String? { value as? String }
    public var intValue: Int? { value as? Int }
    public var doubleValue: Double? { value as? Double }
    public var boolValue: Bool? { value as? Bool }
}

/// One YAML scalar resolved by the YAML 1.2 core schema. Yams hands a
/// ScalarConstructible type the raw Node.Scalar (text + style), so quoting is
/// visible here; Yams' own Bool/Int constructors use YAML 1.1 rules instead.
struct YAMLCoreScalar: Decodable, ScalarConstructible {
    let value: Any

    private static let int = try! NSRegularExpression(pattern: "^[-+]?[0-9]+$")
    private static let float = try! NSRegularExpression(
        pattern: "^[-+]?(\\.[0-9]+|[0-9]+(\\.[0-9]*)?)([eE][-+]?[0-9]+)?$")

    static func construct(from scalar: Node.Scalar) -> YAMLCoreScalar? {
        switch scalar.style {
        case .singleQuoted, .doubleQuoted, .literal, .folded: return YAMLCoreScalar(value: scalar.string)
        case .any, .plain: return YAMLCoreScalar(value: resolvePlain(scalar.string))
        }
    }

    /// Non-Yams decoders expose no scalar style: take the value as a String.
    init(from decoder: Decoder) throws {
        value = try decoder.singleValueContainer().decode(String.self)
    }

    private init(value: Any) { self.value = value }

    static func resolvePlain(_ text: String) -> Any {
        switch text {
        case "", "~", "null", "Null", "NULL": return NSNull()
        case "true", "True", "TRUE": return true
        case "false", "False", "FALSE": return false
        case ".inf", ".Inf", ".INF", "+.inf", "+.Inf", "+.INF": return Double.infinity
        case "-.inf", "-.Inf", "-.INF": return -Double.infinity
        case ".nan", ".NaN", ".NAN": return Double.nan
        default: break
        }
        if matches(int, text), let i = Int(text) { return i }
        if matches(int, text) || matches(float, text), let d = Double(text) { return d }
        return text
    }

    private static func matches(_ regex: NSRegularExpression, _ text: String) -> Bool {
        regex.firstMatch(in: text, range: NSRange(text.startIndex..., in: text)) != nil
    }
}
